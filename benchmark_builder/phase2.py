"""Build, resume and audit the six new conversations using per-candidate checkpoints."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os

os.environ["LOCOMO_BUILD_PHASE"] = "2"
from common import (
    HERE,
    ROOT,
    SOURCE,
    TYPES,
    NOISE_RULE,
    RIPPLE_RULE,
    ANCHOR_RULE,
    ask,
    date,
    guard,
    read,
    save,
    sessions,
    sha,
    summaries,
    turns,
)
from generate import WRITE, compile_sample, packet
from mine import mine
from qc_pipeline import checked, empty_one, require, review, ripple_views, structure, topic_review

WORK = HERE / "tmp/phase2"
IDS = ["conv-26", "conv-30", "conv-42", "conv-43", "conv-49", "conv-50"]
PILOT_SHA = "c9b4bc71dcec2cc6205537079e980ce8d6c48403e6f1740ce284deff83febef2"
SOURCE_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"


def counts(sid):
    return {
        k: 2 + int(sid == "conv-50" and k in ("bounded_temporary", "causal_shift")) for k in TYPES
    }


def evidence_index(s):
    idx = turns(s)
    rows = []
    for n in sessions(s):
        for speaker, items in s.get("observation", {}).get(f"session_{n}_observation", {}).items():
            if isinstance(items, list):
                for item in items:
                    if (
                        isinstance(item, list)
                        and len(item) > 1
                        and isinstance(item[1], str)
                        and item[1] in idx
                    ):
                        rows.append([item[1], speaker, item[0]])
    return rows


def context(s, p, i):
    ns = sessions(s)
    idx = turns(s)
    typ = p["type"]
    p = dict(p)
    baseline = [k for k in p.get("baseline_ids", []) if k in idx]
    b = max([idx[k][0] for k in baseline] or [2])
    setback = {"gradual_drift": 4, "bounded_temporary": 1, "emotional_noise": 2}.get(typ, 0)
    start = min(max(b + 1, ns[-1] // 2 + i % 4), ns[-1] - setback)
    ns2 = [start, start + 2, start + 4] if typ == "gradual_drift" else [start]
    if typ == "implicit_ripple":
        ns2 = [max(2, ns[-1] // 3 + i % 3)]
    p["sessions"] = ns2
    excerpts = packet(s, p)
    for n in ns2:
        for t in s["conversation"][f"session_{n}"][-7:]:
            excerpts[t["dia_id"]] = [t["speaker"], t["text"]]
    return p, excerpts


DESIGN = """You are drafting one benchmark case. The proposed topic is provisional; determine facts from the actual quotes. Use ORIGINAL exact IDs. Return exactly the requested number of QA, even for an anchored ripple. Address the independent QA reader in the THIRD PERSON and name the target speaker. Do not ask the speaker 'you' questions. For bounded questions avoid these words even in a non-temporal idiom: during, while, when, after, before, usually, previously, normally, instead, still, why. Ask 'What is [person]’s ...?' with no phase clause. Prefer one concise continuation by the last speaker after the last turn of an open-ended session; never append after a farewell. Use only provided anchors. For drift the first weak signal must explicitly leave the current practice intact; the final state must clearly replace the same baseline, giving a concrete substitute. For shifts use a credible lasting causal constraint and make both OLD and NEW factual answers distinctive. For bounded set both session-date endpoints in dialogue (write MONTH DAY, YEAR twice). The exception must REPLACE the ordinary state and naturally expire without another utterance. Don't make up an unstated frequency. Ask one neutral question about a specific activity; use the SAME string twice. When possible use two naturally distinctive locations, people or methods, not obvious common-sense alternatives. For emotional noise exaggerate against the very same specific preference in the cited baseline. Use BOTH a person and a discriminating detail when a one-word prior would be trivial. The question asks about the continuing preference, not a historical recollection. In all cases don't tack on unrelated quiz trivia. Match names, chatty tone and the preceding exchange. Supply a minimum sufficient rubric: don't require unstated detail. Put natural English contractions in dialogue."""


def draft(s, plans, i, prev=None, issues=None):
    plan, local = context(s, plans[i], i)
    typ = plan["type"]
    if prev:
        ids = [g.get("after") for g in prev.get("stages", []) if isinstance(g, dict)]
        for k in ids + prev.get("baseline_ids", []) + prev.get("trigger_ids", []):
            if k not in turns(s):
                continue
            n, t = turns(s)[k]
            group = s["conversation"][f"session_{n}"]
            pos = group.index(t)
            for row in group[max(0, pos - 2) : pos + 3]:
                local[row["dia_id"]] = [row["speaker"], row["text"]]
    obs = evidence_index(s)
    if typ == "implicit_ripple":
        for k, _, _ in obs:
            if int(k.split(":")[0][1:]) > len(sessions(s)) // 2:
                _, t = turns(s)[k]
                local[k] = [t["speaker"], t["text"]]
    payload = dict(
        plan=plan,
        other_topics=[p["topic_slot"] for j, p in enumerate(plans) if j != i],
        required_QA=TYPES[typ][1],
        dates={n: str(date(s, n)) for n in sessions(s)},
        original_quotes=local,
        prior=prev,
        issues=issues,
    )
    if typ == "implicit_ripple":
        payload["official_event_index"] = summaries(s)
    if issues:
        payload["additional_original_baseline_candidates"] = obs[::2]
        payload[
            "instruction_on_retry"
        ] = "Address each issue. If a proposed topic or wording repeatedly fails, REPLACE it rather than defending it. Use source-grounded distinct facts, a named subject in the question, and a natural transition. For a bounded case whose obvious answer is guessed, pick a different concrete baseline and exception. No question may refer to the respondent as you."
    if typ != "implicit_ripple":
        instruction = (
            WRITE.split("implicit_ripple: first seek")[0]
            + "\nYou have editorial authorization to INVENT the later event/dialogue for this synthetic case. Only the EARLIER baseline must be proved by ORIGINAL dialogue. Do not look for a real shift, emotion, window or drift. Do not require an original later trigger. Set source_type=synthetic, trigger_ids=[], return ALL required questions. Use an everyday specific change that could coexist with later original facts."
        )
    else:
        instruction = WRITE
    extra = "Use exact ORIGINAL ID to substantiate each citation. For implicit_ripple explicitly report natural_search (attempted original pair and why it succeeds/fails). Try the evidenced native pair FIRST. If absent, rejected, or one side alone yields the gold, plant an early standing qualitative rule, with two possible branches (usual and a specifically named fallback). Use a real confirmed consequential event late in this person's life from the official index to select the fallback. NEVER invent or inject that later fact. For event_anchored use baseline_ids=[], EXACTLY one early stage (1 or 2 turns), real trigger_ids. For naturally_mined use stages=[]. The early rule should sound useful in everyday conversation independently of the future event. The blind question should ask about only the early activity. A proposal that depends on unstated availability/geography is unsupported. Use no numerical arithmetic. A different original event or topic within type is allowed on repair. If the failure was an unsupported baseline, pick an attested specific fact and rebuild. Do not invent earlier original evidence."
    return ask(
        "phase2-draft-" + s["sample_id"] + "-" + str(i),
        instruction
        + "\n"
        + DESIGN
        + "\n"
        + ANCHOR_RULE
        + "\n"
        + (extra if typ == "implicit_ripple" else "")
        + "\n"
        + (
            NOISE_RULE
            if typ == "emotional_noise"
            else RIPPLE_RULE
            if typ == "implicit_ripple"
            else ""
        ),
        payload,
        5200,
    )


def examine(s, sample, c, book):
    problems = checked(sample, c)
    if problems:
        return dict(issues=problems)
    with ThreadPoolExecutor(6) as pool:
        r = pool.submit(review, s, sample, c, book)
        views = pool.submit(ripple_views, sample, c) if c["evo_type"] == "implicit_ripple" else None
        jobs = [
            (j, pool.submit(empty_one, sample, c, j, book[f"{c['evo_id']}.{j}"], m))
            for j in range(len(c["qa_pairs"]))
            for m in ("timem", "nemori")
        ]
        sem = r.result()
        v = views.result() if views else {}
        e = [dict(question_index=j, **x.result()) for j, x in jobs]
    if not sem["pass"] or sem["issues"]:
        problems.extend(sem["issues"] or [sem["reason"]])
    problems.extend(side + ": " + row["reason"] for side, row in v.items() if row["sufficient"])
    problems.extend(
        "No-memory reader guessed the gold: " + x["question"] + " / " + x["prediction"]
        for x in e
        if x["label"] == "CORRECT"
    )
    return dict(issues=problems, semantics=sem, views=v, empty=e)


def build_case(s, plans, i, folder, limit, feedback=None):
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob("attempt-*.json"))
    override = folder / "editor.json"
    if (
        existing
        and not feedback
        and not override.exists()
        and not read(existing[-1])["audit"]["issues"]
    ):
        return read(existing[-1])["draft"]
    prior = read(existing[-1])["draft"] if existing else None
    errors = feedback or (read(existing[-1])["audit"]["issues"] if existing else [])
    for n in range(len(existing) + 1, limit + 1):
        if override.exists():
            d = read(override)
            override.rename(folder / f"editor-used-{n}.json")
        elif (
            prior
            and prior.get("stages")
            and prior.get("questions")
            and prior.get("baseline_fact")
            and errors
        ):
            from targeted_repair import propose

            d = propose(
                s, plans[i], prior, errors, [p["topic_slot"] for j, p in enumerate(plans) if i != j]
            )
        else:
            d = draft(s, plans, i, prior, errors)
        try:
            sample, book = compile_sample(s, [plans[i]], [d])
            audit = examine(s, sample, sample["evolution_qa"][0], book)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            audit = {"issues": [f"Invalid generated case {type(exc).__name__}: {exc}"]}
        save(folder / f"attempt-{n:03}.json", {"draft": d, "audit": audit})
        if not audit["issues"]:
            return d
        errors = audit["issues"]
        prior = d
        print(s["sample_id"], i, n, str(errors)[:240], flush=True)
    raise ValueError(f"{s['sample_id']} slot {i} exceeded {limit} attempts: {errors}")


def build(s, limit=8):
    sid = s["sample_id"]
    folder = WORK / sid
    planpath = folder / "plans.json"
    plans = (read(planpath) if planpath.exists() else mine(s, folder, sum(counts(sid).values())))[
        "plans"
    ]
    require(Counter(x["type"] for x in plans) == counts(sid), f"{sid}: incorrect planning quotas")
    seen = Counter()
    for p in plans:
        seen[p["type"]] += 1
        p.setdefault("evo_id", f"{sid}_{p['type']}_{seen[p['type']]:02d}")
    with ThreadPoolExecutor(5) as pool:
        jobs = [
            pool.submit(build_case, s, plans, i, folder / f"slot-{i:02}", limit)
            for i in range(len(plans))
        ]
        drafts = [f.result() for f in jobs]
    for cycle in range(4):
        sample, book = compile_sample(s, plans, drafts)
        duplicates = []
        seen = set()
        for i, c in enumerate(sample["evolution_qa"]):
            slot = c["topic_slot"].casefold()
            if slot in seen:
                duplicates.append(i)
            seen.add(slot)
        if duplicates:
            for i in duplicates:
                drafts[i] = build_case(
                    s,
                    plans,
                    i,
                    folder / f"slot-{i:02}",
                    limit,
                    [
                        "Duplicate focal topic. Pick a substantively DIFFERENT explicitly grounded habit or entity using the additional original evidence and avoid every reserved topic."
                    ],
                )
            continue
        hard = structure(s, sample, counts(sid))
        require(not any(hard.values()), str(hard))
        with ThreadPoolExecutor(5) as pool:
            audit = list(pool.map(lambda c: examine(s, sample, c, book), sample["evolution_qa"]))
        topics = topic_review(sample)
        issues = {i: r["issues"].copy() for i, r in enumerate(audit) if r["issues"]}
        for collision in topics["conflicts"]:
            i = next(
                i
                for i, c in enumerate(sample["evolution_qa"])
                if c["evo_id"] == collision["cases"][-1]
            )
            issues.setdefault(i, []).append(collision["reason"] + " Choose an independent topic.")
        if not issues:
            save(folder / "accepted.json", sample)
            save(folder / "rubrics.json", book)
            save(
                folder / "audit.json",
                dict(cases=audit, topics=topics, sha256=sha(folder / "accepted.json")),
            )
            guard()
            print("PASS", sid, flush=True)
            return
        save(folder / f"merged-rejections-{cycle}.json", issues)
        for i, errors in issues.items():
            drafts[i] = build_case(s, plans, i, folder / f"slot-{i:02}", limit, errors)
    raise ValueError("Merged review retry limit: " + sid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*", default=IDS)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    guard()
    require(sha(SOURCE) == SOURCE_SHA, "official source SHA changed")
    samples = {s["sample_id"]: s for s in read(SOURCE)}
    for sid in args.ids:
        require(sid in IDS, "not a new Phase 2 conversation")
        if (WORK / sid / "audit.json").exists():
            continue
        try:
            build(samples[sid], args.limit)
        except Exception as exc:
            save(
                WORK / sid / "interruption.json",
                dict(error=str(exc), kind=type(exc).__name__, attempt_limit=args.limit),
            )
            print("REQUIRES FOLLOW-UP", sid, str(exc), flush=True)
