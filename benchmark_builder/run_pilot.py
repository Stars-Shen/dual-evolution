"""Run/resume the single-conversation pilot and stop before Phase 2."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from common import CACHE, HERE, OUT, guard, inventory, read, save, sha
from draft import drafts
from generate import compile_sample, generate, get_plans
from qc_pipeline import (
    ripple_views,
    checked,
    structure,
    review,
    empty_one,
    rubric_lock,
    require,
    topic_review,
)
from packets import export


def verify_preserved(old, new):
    """Verify all accepted text, insertion anchors, QA, evidence and other case metadata."""
    from copy import deepcopy
    from common import turns

    old_turns, new_turns = turns(old), turns(new)
    original = {c["evo_id"]: c for c in old["evolution_qa"]}
    for case in new["evolution_qa"]:
        prev = original[case["evo_id"]]
        if case["evo_type"] == "implicit_ripple" and case["topic_slot"] == prev["topic_slot"]:
            # For a retained ripple scenario this request revises the question only.
            def excerpts(idx, keys):
                return [(idx[k][1]["speaker"], idx[k][1]["text"]) for k in keys]

            for field in ("baseline_evidence", "trigger_evidence"):
                require(
                    excerpts(old_turns, prev[field]) == excerpts(new_turns, case[field]),
                    "Retained ripple evidence changed",
                )
            require(
                [g["after"] for g in prev["stage_evidence"]]
                == [g["after"] for g in case["stage_evidence"]],
                "Retained ripple anchor changed",
            )
            require(
                [(q["answer"], q["query_after_session"]) for q in prev["qa_pairs"]]
                == [(q["answer"], q["query_after_session"]) for q in case["qa_pairs"]],
                "Retained ripple gold/checkpoint changed",
            )
        if case["evo_type"] in {"emotional_noise", "implicit_ripple"}:
            continue
        prev = original[case["evo_id"]]

        def normalized(c, index):
            c = deepcopy(c)
            c.pop("source", None)
            for q in c["qa_pairs"]:
                if "diagnostic_subtype" in q:
                    q["sub_type"] = q.pop("diagnostic_subtype")

            def evidence(keys):
                return [
                    (index[k][0], index[k][1]["speaker"], index[k][1]["text"])
                    if "_inj_" in k
                    else k
                    for k in keys
                ]

            for field in ("baseline_evidence", "trigger_evidence", "temporary_evidence"):
                if field in c:
                    c[field] = evidence(c[field])
            for g in c["stage_evidence"]:
                g["evidence"] = evidence(g["evidence"])
            return c

        require(
            normalized(prev, old_turns) == normalized(case, new_turns),
            "Protected case altered: " + case["evo_id"],
        )


def tally():
    report = {}
    for provider in ["luna", "qwen"]:
        totals = defaultdict(float)
        for f in (CACHE / provider).glob("*.json"):
            rec = read(f)
            u = rec["usage"]
            for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
                totals[k] += u.get(k, 0) or 0
            totals["requests"] += 1
            totals["incomplete"] += rec["finish"] != "stop"
        report[provider] = dict(totals)
    ledger = CACHE / "budget.json"
    report["luna"]["reserved_without_receipt"] = sum(
        not (CACHE / "luna" / f"{digest}.json").exists()
        for digest in (read(ledger) if ledger.exists() else {})
    )
    return report


def run(preserve=None):
    guard("start")
    s = inventory()
    edits = HERE / "briefs" / f"{s['sample_id']}-edits.json"
    if edits.exists():
        # Complete, editorially reviewed candidates. Revalidate them without regenerating
        # accepted prose. Derive repair briefs from the actual candidate/real evidence.
        rows = read(edits)
        initial = [rows[str(i)] for i in range(len(rows))]
        from collections import Counter
        from common import TYPES

        counts = Counter()
        plans = []
        for d in initial:
            typ = d["evo_type"]
            counts[typ] += 1
            plans.append(
                dict(
                    type=typ,
                    sessions=[int(g["after"].split(":")[0][1:]) for g in d["stages"]],
                    idea=d["rationale"],
                    **{
                        k: d[k]
                        for k in (
                            "topic_slot",
                            "target_speaker",
                            "entities",
                            "source_type",
                            "baseline_ids",
                            "trigger_ids",
                        )
                    },
                )
            )
        require(counts == {k: 2 for k in TYPES}, "incomplete reviewed pilot seed")
    else:
        plans = get_plans(s)
        initial = drafts(s, plans)
    guard("inventory and candidate selection")
    history = OUT / ("reviewed_refresh_rounds" if edits.exists() else "rounds")
    history.mkdir(exist_ok=True)
    for round_no in range(1, 9):
        folder = history / str(round_no)
        folder.mkdir(exist_ok=True)
        raw = initial if round_no == 1 else read(history / str(round_no - 1) / "next.json")
        failures = defaultdict(list)
        # Check individual candidates before compiling the whole sample.
        for i, (p, d) in enumerate(zip(plans, raw, strict=True)):
            try:
                single, _ = compile_sample(s, [p], [d])
                failures[i].extend(checked(single, single["evolution_qa"][0]))
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                failures[i].append(str(exc))
        failures = {i: v for i, v in failures.items() if v}
        if not failures:
            sample, book = compile_sample(s, plans, raw)
            seen = set()
            for i, c in enumerate(sample["evolution_qa"]):
                slot = c["topic_slot"].lower()
                if slot in seen:
                    failures[i] = ["duplicate topic_slot"]
                seen.add(slot)
            if not failures:
                hard = structure(s, sample)
                require(not any(hard.values()), str(hard))
                guard(f"round {round_no}: injection and structural checks")
                data = folder / "pilot.json"
                save(data, [sample])
                rubric_lock(data, book)
                cases = sample["evolution_qa"]
                with ThreadPoolExecutor(8) as ex:
                    jobs = [ex.submit(review, s, sample, c, book) for c in cases]
                    empty_jobs = [
                        (i, j, m, ex.submit(empty_one, sample, c, j, book[f"{c['evo_id']}.{j}"], m))
                        for i, c in enumerate(cases)
                        for j in range(len(c["qa_pairs"]))
                        for m in ("timem", "nemori")
                    ]
                    reviews = [job.result() for job in jobs]
                    controls = [
                        dict(case=i, question_index=j, **f.result()) for i, j, m, f in empty_jobs
                    ]
                partial = {}
                for i, c in enumerate(cases):
                    if c["evo_type"] == "implicit_ripple":
                        views = ripple_views(sample, c)
                        partial[c["evo_id"]] = views
                        for side, decision in views.items():
                            if decision["sufficient"]:
                                failures.setdefault(i, []).append(
                                    f"Gold follows from {side} alone with the question: {decision['reason']}. Remove the premise from the question and ensure both time-separated facts are required."
                                )
                orthogonal = topic_review(sample)
                for collision in orthogonal["conflicts"]:
                    keys = collision["cases"]
                    index = next(i for i, c in enumerate(cases) if c["evo_id"] == keys[-1])
                    failures.setdefault(index, []).append(collision["reason"])
                for i, r in enumerate(reviews):
                    if not r["pass"] or r["issues"]:
                        failures.setdefault(i, []).extend(r["issues"] or [r["reason"]])
                for r in controls:
                    if r["label"] == "CORRECT":
                        failures.setdefault(r["case"], []).append(
                            "Empty reader recovered the answer: "
                            + r["question"]
                            + " / "
                            + r["prediction"]
                            + ". Rewrite underlying question to probe grounded specifics, preserve neutral pair when bounded."
                        )
                audit = {
                    "ripple_views": partial,
                    "topic_orthogonality": orthogonal,
                    "structure": hard,
                    "future_and_semantics": reviews,
                    "empty_memory": controls,
                    "locked_sha256": sha(data),
                }
                save(folder / "qc.json", audit)
                if not failures:
                    if preserve:
                        verify_preserved(read(preserve)[0], sample)
                    save(OUT / "pilot.json", [sample])
                    rubric_lock(OUT / "pilot.json", book)
                    export([sample], OUT / "human_preview", n=10)
                    audit["human_packet"] = {
                        "preview_cases": 10,
                        "preview_blind_turns": 10,
                        "full_50": "deferred until merged dataset",
                    }
                    audit["round"] = round_no
                    save(OUT / "qc.json", audit)
                    save(OUT / "usage.json", tally())
                    guard("four QC gates and human pilot packets")
                    return
        save(folder / "failures.json", failures)
        print("Round", round_no, "rewrite", failures, flush=True)
        if round_no == 8:
            break
        if preserve:
            for i in failures:
                if plans[i]["type"] not in {"emotional_noise", "implicit_ripple"}:
                    raise RuntimeError(f"Protected case {i} needs review: {failures[i]}")
        new = raw.copy()
        with ThreadPoolExecutor(5) as ex:
            jobs = {i: ex.submit(generate, s, plans, i, msg, raw[i]) for i, msg in failures.items()}
            for i, f in jobs.items():
                new[i] = f.result()
        save(folder / "next.json", new)
        guard(f"round {round_no}: correction")
    save(OUT / "usage.json", tally())
    raise RuntimeError("Pilot requires more repairs; no release")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--preserve-from", type=Path)
    run(parser.parse_args().preserve_from)
