"""Assemble and repair in the final, shared conversation context; resume each revision."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from phase2 import *
from repair_dev import to_draft
from upgrade_dev import upgrade
from targeted_repair import propose
from checkpoints import align


def valid(d):
    return (
        isinstance(d, dict)
        and all(
            d.get(k)
            for k in ("source_type", "target_speaker", "baseline_fact", "questions", "topic_slot")
        )
        and isinstance(d.get("stages"), list)
        and isinstance(d.get("baseline_ids"), list)
        and isinstance(d.get("trigger_ids"), list)
    )


def best(folder, base=None):
    for path in [folder / "editor.json"] + list(
        reversed(sorted(folder.glob("editor-used-*.json"), key=lambda x: x.stat().st_mtime))
    ):
        # Later successful trials should supersede consumed editorial drafts.
        if path.is_file() and path.name == "editor.json":
            return read(path)
    attempts = [read(p) for p in sorted(folder.glob("attempt-*.json"))]
    passed = [x["draft"] for x in attempts if not x["audit"]["issues"] and valid(x["draft"])]
    if passed:
        return passed[-1]
    if base:
        return base
    for x in reversed(attempts):
        if valid(x["draft"]):
            return x["draft"]
    return None


def run(s, old, limit):
    sid = s["sample_id"]
    f = WORK / sid
    if (f / "audit.json").exists():
        return
    dev = old is not None
    folder = f / "integration"
    folder.mkdir(parents=True, exist_ok=True)
    if dev:
        base, prevbook = upgrade(s, old, read(ROOT / "locomo3_minidev_v3.rubric.json")["items"])
        oldrows = [to_draft(base, c, prevbook) for c in base["evolution_qa"]]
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
            for c, d in zip(base["evolution_qa"], oldrows)
        ]
    else:
        plans = read(f / "plans.json")["plans"]
        oldrows = [None] * len(plans)
        require(Counter(p["type"] for p in plans) == counts(sid), "invalid plans")
    previous = sorted(folder.glob("round-*/drafts.json"))
    rows = (
        read(previous[-1])
        if previous
        else [best(f / f"slot-{i:02}", oldrows[i]) for i in range(len(plans))]
    )
    if not previous:
        with ThreadPoolExecutor(8) as pool:
            jobs = {i: pool.submit(draft, s, plans, i) for i, d in enumerate(rows) if d is None}
            for i, job in jobs.items():
                rows[i] = job.result()
    for n in range(int(previous[-1].parent.name[6:]) if previous else 1, limit + 1):
        rdir = folder / f"round-{n:03}"
        rdir.mkdir(exist_ok=True)
        for i in range(len(rows)):
            patch = folder / f"edit-{i:02}.json"
            if patch.exists():
                rows[i] = read(patch)
                patch.rename(rdir / f"applied-{i:02}.json")
        rows = [align(s, p["type"], d) for p, d in zip(plans, rows)]
        save(rdir / "drafts.json", rows)
        errors = {}
        cases_seen = Counter()
        for i, (p, d) in enumerate(zip(plans, rows)):
            try:
                one, b = compile_sample(s, [p], [d])
                issues = checked(one, one["evolution_qa"][0])
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                issues = [str(exc)]
            if issues:
                errors[i] = issues
        if not errors:
            sample, b = compile_sample(s, plans, rows)
            split = "dev_upgraded" if dev else "unseen_test"
            sample["split"] = split
            for i, c in enumerate(sample["evolution_qa"]):
                slot = c["topic_slot"].casefold()
                cases_seen[slot] += 1
                if cases_seen[slot] > 1:
                    errors[i] = [
                        "Topic duplicates an earlier case. Select an entirely unrelated original fact for this case."
                    ]
            if not errors:
                hard = structure(s, sample, counts(sid), split)
                assert not any(hard.values()), hard
                with ThreadPoolExecutor(8) as pool:
                    rec = list(pool.map(lambda c: examine(s, sample, c, b), sample["evolution_qa"]))
                    topics = topic_review(sample)
                errors = {i: r["issues"].copy() for i, r in enumerate(rec) if r["issues"]}
                for issue in topics["conflicts"]:
                    j = next(
                        i
                        for i, c in enumerate(sample["evolution_qa"])
                        if c["evo_id"] == issue["cases"][-1]
                    )
                    errors.setdefault(j, []).append(
                        "Distinct focal entity required: " + issue["reason"]
                    )
                save(rdir / "audit.json", dict(cases=rec, topics=topics))
                if not errors:
                    save(f / "accepted.json", sample)
                    save(f / "rubrics.json", b)
                    save(
                        f / "audit.json",
                        dict(cases=rec, topics=topics, sha256=sha(f / "accepted.json")),
                    )
                    if dev:
                        changes = [
                            dict(evo_id=c["evo_id"], previous=c, updated=nc)
                            for i, (c, nc) in enumerate(
                                zip(old["evolution_qa"], sample["evolution_qa"])
                            )
                            if c["evo_type"] == "bounded_temporary" or rows[i] != oldrows[i]
                        ]
                        save(f / "lineage.json", changes)
                    guard()
                    print("PASS", sid, flush=True)
                    return
        save(rdir / "issues.json", errors)
        print(sid, n, [(i, str(e[0])[:95]) for i, e in errors.items()], flush=True)
        if n == limit:
            break

        def repair(i):
            p = plans[i]
            d = rows[i]
            if valid(d):
                new = propose(
                    s,
                    p,
                    d,
                    errors[i],
                    [v.get("topic_slot", "") for j, v in enumerate(rows) if j != i],
                )
                if valid(new):
                    return new
            return draft(s, plans, i, d if valid(d) else None, errors[i])

        with ThreadPoolExecutor(8) as pool:
            updates = list(pool.map(repair, errors))
        for i, new in zip(errors, updates):
            rows[i] = new
        save(folder / f"round-{n+1:03}/drafts.json", rows)
    raise RuntimeError(f"Integration retry limit {limit}: {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    guard()
    assert sha(SOURCE) == SOURCE_SHA
    ds = {s["sample_id"]: s for s in read(SOURCE)}
    old = {s["sample_id"]: s for s in read(ROOT / "locomo3_minidev_v3.json")}
    for sid in args.ids:
        assert sid in set(IDS) | set(old)
        try:
            run(ds[sid], old.get(sid), args.limit)
        except Exception as exc:
            save(WORK / sid / "integration-stop.json", dict(limit=args.limit, error=str(exc)))
            print("INTEGRATION FOLLOW-UP", sid, repr(exc), flush=True)
