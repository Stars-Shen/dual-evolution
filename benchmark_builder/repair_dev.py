"""Preserve passing v3 text, amend failed cases with an explicit before/after lineage."""
from concurrent.futures import ThreadPoolExecutor
from phase2 import *
from upgrade_dev import upgrade
from qc_pipeline import topic_review


def to_draft(s, c, book):
    idx = turns(s)
    d = dict(
        topic_slot=c["topic_slot"],
        target_speaker=c["target_speaker"],
        entities=c["core_entities"],
        source_type=c["source_type"],
        baseline_fact=c["baseline_fact"],
        baseline_ids=[] if c["source_type"] == "event_anchored" else c["baseline_evidence"],
        trigger_ids=c["trigger_evidence"] if c["evo_type"] == "implicit_ripple" else [],
        rationale=c["rationale"],
        stages=[],
        questions=[],
    )
    for k in ("window_start", "window_end"):
        if k in c:
            d[k] = c[k]
    for g in c["stage_evidence"]:
        d["stages"].append(
            dict(
                after=g["after"],
                turns=[{k: idx[x][1][k] for k in ("speaker", "text")} for x in g["evidence"]],
            )
        )
    for j, q in enumerate(c["qa_pairs"]):
        r = book[f"{c['evo_id']}.{j}"]
        d["questions"].append(
            dict(
                question=q["question"],
                answer=q["answer"],
                session=int(q["query_after_session"][8:]),
                required=r["required"],
                forbidden=r["forbidden"],
            )
        )
    return d


def patch_question(d, q, a, req, forb):
    d["questions"][0].update(question=q, answer=a, required=req, forbidden=forb)


def dev_run(s, original, limit=9):
    sid = s["sample_id"]
    folder = WORK / sid
    base, book = upgrade(original, s, read(ROOT / "locomo3_minidev_v3.rubric.json")["items"])
    old_audits = read(folder / "review.json")["cases"]
    ds = [to_draft(base, c, book) for c in base["evolution_qa"]]
    plans = [
        dict(
            type=c["evo_type"],
            evo_id=c["evo_id"],
            topic_slot=c["topic_slot"],
            source_type=c["source_type"],
            target_speaker=c["target_speaker"],
            entities=c["core_entities"],
            idea=c["rationale"],
            baseline_ids=d["baseline_ids"],
            trigger_ids=d["trigger_ids"],
            sessions=[int(g["after"].split(":")[0][1:]) for g in d["stages"]],
        )
        for c, d in zip(base["evolution_qa"], ds)
    ]
    for i, (c, a) in enumerate(zip(base["evolution_qa"], old_audits)):
        f = folder / f"slot-{i:02}"
        f.mkdir(exist_ok=True)
        if not (f / "attempt-001.json").exists():
            save(f / "attempt-001.json", dict(draft=ds[i], audit=a))
        if len(list(f.glob("attempt-*.json"))) > 1 or not a["issues"]:
            continue
        eid = c["evo_id"]
        d = to_draft(base, c, book)
        if eid == "conv-41_ripple_01":
            patch_question(
                d,
                "How well does Maria's household fit the pet terms of her current lease?",
                "It conflicts with the no-dogs clause; Coco lives in the flat.",
                "Identifies the conflict between the dog at home and the existing lease.",
                "Says her household complies or that the landlord has allowed an exception.",
            )
        elif eid == "conv-41_ripple_02":
            patch_question(
                d,
                "Who, if anyone, can accompany John on his breakfast-time creek outings under his standing routine?",
                "Max can no longer accompany him. No new companion is established.",
                "Recognizes that Max cannot join him; any other companion is unconfirmed.",
                "Claims Max can join him or names a replacement without evidence.",
            )
        elif eid == "conv-48_ripple_02":
            patch_question(
                d,
                "Can Jolene meet Mia in person for their Friday coffee this week?",
                "She cannot; she is away on retreat in Phuket.",
                "She cannot attend the Boston coffee meetup in person because she is away.",
                "She can attend the cafe meetup in person.",
            )
        elif eid == "conv-47_bounded_temporary_01":
            for q in d["questions"]:
                q[
                    "question"
                ] = "What activity would James pick for an outing on the neighborhood pavement?"
        elif eid == "conv-47_bounded_temporary_02":
            for q in d["questions"]:
                q["question"] = "What does John plan to do on his beach outing?"
        else:
            continue
        save(f / "editor.json", d)
    with ThreadPoolExecutor(5) as pool:
        rows = list(
            pool.map(
                lambda i: build_case(original, plans, i, folder / f"slot-{i:02}", limit),
                range(len(plans)),
            )
        )
    for rnd in range(4):
        result, b = compile_sample(original, plans, rows)
        result["split"] = "dev_upgraded"
        hard = structure(original, result, split="dev_upgraded")
        require(not any(hard.values()), str(hard))
        with ThreadPoolExecutor(5) as pool:
            audits = list(
                pool.map(lambda c: examine(original, result, c, b), result["evolution_qa"])
            )
        topics = topic_review(result)
        problems = {i: r["issues"].copy() for i, r in enumerate(audits) if r["issues"]}
        for conf in topics["conflicts"]:
            i = next(
                i for i, c in enumerate(result["evolution_qa"]) if c["evo_id"] == conf["cases"][-1]
            )
            problems.setdefault(i, []).append(conf["reason"])
        if not problems:
            changes = []
            for i, (old, new) in enumerate(zip(s["evolution_qa"], result["evolution_qa"])):
                if rows[i] != ds[i] or new["evo_type"] == "bounded_temporary":
                    changes.append(
                        dict(
                            evo_id=old["evo_id"],
                            previous=old,
                            updated=new,
                            original_qc=old_audits[i]["issues"],
                        )
                    )
            save(folder / "lineage.json", changes)
            save(folder / "accepted.json", result)
            save(folder / "rubrics.json", b)
            save(
                folder / "audit.json",
                dict(cases=audits, topics=topics, sha256=sha(folder / "accepted.json")),
            )
            print("PASS", sid, flush=True)
            return
        save(folder / f"merged-rejections-{rnd}.json", problems)
        for i, errs in problems.items():
            rows[i] = build_case(original, plans, i, folder / f"slot-{i:02}", limit, errs)
    raise RuntimeError("dev merged review limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--limit", type=int, default=9)
    args = parser.parse_args()
    guard()
    originals = {s["sample_id"]: s for s in read(SOURCE)}
    for sample in read(ROOT / "locomo3_minidev_v3.json"):
        sid = sample["sample_id"]
        if args.ids and sid not in args.ids or (WORK / sid / "audit.json").exists():
            continue
        try:
            dev_run(sample, originals[sid], args.limit)
        except Exception as exc:
            save(WORK / sid / "interruption.json", dict(error=str(exc), limit=args.limit))
            print("REQUIRES FOLLOW-UP", sid, str(exc), flush=True)
