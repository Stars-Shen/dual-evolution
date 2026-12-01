"""Recheck the content-bound receipts from all ten conversations, then publish the release."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys
from phase2 import *
from common import DEV, OUT, CACHE
from full_packets import human_packets
from qc_pipeline import rubric_lock
from compatibility import check


def usage(folder):
    rows = [read(p) for p in (folder / "luna").glob("*.json")]
    totals = {
        k: sum(r["usage"].get(k) or 0 for r in rows)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
    }
    ledger = folder / "budget.json"
    totals.update(
        receipts=len(rows),
        unreceipted=sum(
            not (folder / "luna" / f"{k}.json").is_file()
            for k in (read(ledger) if ledger.exists() else {})
        ),
    )
    return totals


def release():
    guard()
    require(
        sha(SOURCE) == SOURCE_SHA and sha(OUT / "pilot.json") == PILOT_SHA, "source/pilot mismatch"
    )
    sources = read(SOURCE)
    samples = []
    book = {}
    audits = {}
    table = []
    for original in sources:
        sid = original["sample_id"]
        split = "dev_upgraded" if sid in DEV else "unseen_test"
        if sid == "conv-44":
            s = read(OUT / "pilot.json")[0]
            b = read(OUT / "rubrics_v1.json")
            r = read(OUT / "qc.json")
            require(
                b["dataset_sha256"] == r["locked_sha256"] == PILOT_SHA
                and len(r["future_and_semantics"]) == 10,
                "pilot QC binding",
            )
            cases = s["evolution_qa"]
            records = [
                dict(
                    semantics=r["future_and_semantics"][i],
                    empty=[v for v in r["empty_memory"] if v["case"] == i],
                    views=r["ripple_views"].get(c["evo_id"], {}),
                    issues=[],
                )
                for i, c in enumerate(cases)
            ]
            topics = r["topic_orthogonality"]
            items = b["items"]
        else:
            f = WORK / sid
            p = f / "accepted.json"
            s = read(p)
            r = read(f / "audit.json")
            require(sha(p) == r["sha256"], "stale acceptance: " + sid)
            records = r["cases"]
            items = read(f / "rubrics.json")
            topics = r["topics"]
        require(
            not any(structure(original, s, counts(sid), split).values()), "hard gate failed " + sid
        )
        require(
            not topics["conflicts"] and len(records) == len(s["evolution_qa"]),
            "semantic coverage " + sid,
        )
        controls = 0
        masks = 0
        for c, r in zip(s["evolution_qa"], records, strict=True):
            sem = r["semantics"]
            idx = turns(s)
            early = min(idx[k][0] for k in c["baseline_evidence"] + c["trigger_evidence"])
            require(
                sem["pass"]
                and not sem["issues"]
                and sem["sessions_checked"] == [n for n in sessions(s) if n >= early],
                "future review incomplete " + c["evo_id"],
            )
            expected = {(j, m) for j in range(len(c["qa_pairs"])) for m in ("timem", "nemori")}
            require(
                {(z["question_index"], z["method"]) for z in r["empty"] if z["label"] == "WRONG"}
                == expected
                and len(r["empty"]) == len(expected),
                "failed/absent empty audit",
            )
            for z in r["empty"]:
                require(
                    z["question"] == c["qa_pairs"][z["question_index"]]["question"],
                    "obsolete question",
                )
            controls += len(r["empty"])
            if c["evo_type"] == "implicit_ripple":
                require(
                    set(r["views"]) == {"baseline_evidence", "trigger_evidence"}
                    and all(v["sufficient"] is False for v in r["views"].values()),
                    "one-sided ripple",
                )
                masks += 2
        require(not (set(book) & set(items)), "duplicate qid")
        book.update(items)
        samples.append(s)
        audits[sid] = dict(cases=records, topic_review=topics)
        table.append(
            dict(
                sample_id=sid,
                split=split,
                original_turns=len(turns(original)),
                injected_turns=len(turns(s)) - len(turns(original)),
                cases=len(records),
                qa=len(items),
                ripples=dict(
                    Counter(
                        c["source_type"]
                        for c in s["evolution_qa"]
                        if c["evo_type"] == "implicit_ripple"
                    )
                ),
                empty=controls,
                masks=masks,
            )
        )
    require(
        len(samples) == 10 and sum(r["cases"] for r in table) == 102 and len(book) == 164,
        "release counts",
    )
    out = ROOT / "data"
    human = HERE / "human_eval"
    out.mkdir(exist_ok=True)
    human.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=WORK) as tmp:
        tmp = Path(tmp)
        data = tmp / "locomo10_evo_v1.json"
        save(data, samples)
        rubric_lock(data, book)
        check(data, tmp / "rubrics_v1.json")
        human_packets(samples, tmp / "human")
        guard()
        for p in (data, tmp / "rubrics_v1.json"):
            os.replace(p, out / p.name)
        for p in (tmp / "human").iterdir():
            os.replace(p, human / p.name)
    fullsha = sha(out / "locomo10_evo_v1.json")
    costs = {"pilot": usage(HERE / "cache"), "phase2": usage(CACHE)}
    history = {p.parent.name: read(p) for p in WORK.glob("conv-*/interruption.json")}
    outcomes = {}
    for sid, segment in audits.items():
        case_rows = segment["cases"]
        outcomes[sid] = dict(
            structure_pass=len(case_rows),
            future_consistency_pass=len(case_rows),
            adjudicated=sum("first_reader" in case["semantics"] for case in case_rows),
            topic_conflicts=len(segment["topic_review"]["conflicts"]),
            no_memory={
                m: dict(
                    correct=sum(
                        e["label"] == "CORRECT"
                        for c in case_rows
                        for e in c["empty"]
                        if e["method"] == m
                    ),
                    n=sum(e["method"] == m for c in case_rows for e in c["empty"]),
                )
                for m in ("timem", "nemori")
            },
            one_sided_insufficient=sum(
                not z["sufficient"] for c in case_rows for z in c["views"].values()
            ),
        )
    limits = [
        dict(log=p.name, message=line)
        for p in sorted(WORK.glob("*.log"))
        for line in p.read_text(errors="replace").splitlines()
        if "REQUIRES FOLLOW-UP" in line or "INTEGRATION FOLLOW-UP" in line
    ]
    native = {
        sid: read(WORK / sid / "native-review/search.json")
        for sid in IDS
        if (WORK / sid / "native-review/search.json").is_file()
    }
    report = dict(
        outcomes=outcomes,
        native_candidate_review=native,
        retry_limits=limits,
        dataset_sha256=fullsha,
        pilot_sha256=PILOT_SHA,
        table=table,
        cloud_usage=costs,
        previous_interruptions=history,
        freeze_diff="",
        parsers=["TiMem", "A-MEM", "Nemori", "Dual-Axis v1.5"],
    )
    save(WORK / "full-qc-receipts.json", audits)
    save(out / "locomo10_evo_v1.qc.json", report)
    save(
        out / "dev_upgrade_lineage.json",
        {sid: read(WORK / sid / "lineage.json") for sid in sorted(DEV)},
    )
    print(report)


if __name__ == "__main__":
    release()
