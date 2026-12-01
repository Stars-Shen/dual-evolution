"""Faithfully migrate the three published v3 conversations and separately review any exceptions."""
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from phase2 import WORK, examine
from common import (
    DEV,
    ROOT,
    TYPES,
    SCORE_SUBTYPE,
    SOURCE,
    date,
    guard,
    read,
    save,
    sessions,
    sha,
    turns,
)
from qc_pipeline import require, structure, topic_review

PAIRS = {
    "conv-41_bounded_temporary_01": (
        "How does Maria find a quiet moment for herself?",
        "She sits quietly without music.",
        "She takes a moment to herself and listens to her favorite tunes.",
    ),
    "conv-41_bounded_temporary_02": (
        "What venue does Maria have in mind for game night with her friends?",
        "The community room.",
        "Her own place.",
    ),
    "conv-47_bounded_temporary_01": (
        "How does James get around outdoors for recreation?",
        "On foot.",
        "On his skateboard.",
    ),
    "conv-47_bounded_temporary_02": (
        "What does an outing at the beach look like for John?",
        "He just walks along the beach, leaving his metal detector at home.",
        "He searches the beach with his metal detector.",
    ),
    "conv-48_bounded_temporary_01": (
        "What does Deborah take to the waterside spot near her mother's old house?",
        "A small photo of her mother.",
        "Her mother's amulet.",
    ),
    "conv-48_bounded_temporary_02": (
        "What can someone hear in the background at Jolene's yoga practice?",
        "Silence.",
        "Music by Nils Frahm and Ólafur Arnalds.",
    ),
}


def upgrade(original, old, book):
    s = deepcopy(old)
    s["split"] = "dev_upgraded"
    remap = {}
    anchors = {}
    for n in sessions(s):
        anchor = None
        serial = 0
        for t in s["conversation"][f"session_{n}"]:
            k = t["dia_id"]
            if "_inj_" in k:
                serial += 1
                t["dia_id"] = f"{anchor}_inj_{serial}"
                anchors[k] = anchor
            else:
                anchor = k
                serial = 0
            remap[k] = t["dia_id"]
    cases = []
    rubrics = {}
    inverse = {v: k for k, v in SCORE_SUBTYPE.items()}
    for prev in old["evolution_qa"]:
        typ = prev["evo_type"]
        eid = prev["evo_id"]
        source = prev.get("source", "synthetic")
        source = "naturally_mined" if source == "natural" else source
        staged = prev.get("stage_evidence", [])
        if source == "event_anchored":
            anchor = anchors[prev["baseline_evidence"][0]]
            staged = [
                dict(
                    stage=1,
                    session=prev["earlier_session"],
                    evidence=[k for k, a in anchors.items() if a == anchor],
                )
            ]

        def refs(field):
            return [remap[k] for k in prev[field]]

        c = dict(
            evo_id=eid,
            evo_type=typ,
            target_speaker=prev["target_speaker"],
            topic_slot=prev["topic_slot"],
            core_entities=[prev["topic_slot"].replace("_", " ")],
            baseline_fact=prev["baseline_fact"],
            baseline_evidence=refs("baseline_evidence"),
            trigger_evidence=refs("trigger_evidence"),
            gold_action=prev["gold_action"],
            qa_pairs=deepcopy(prev["qa_pairs"]),
            stage_evidence=[
                dict(
                    stage=g["stage"],
                    session=g["session"],
                    evidence=[remap[k] for k in g["evidence"]],
                    after=anchors[g["evidence"][0]],
                )
                for g in staged
            ],
            source_type=source,
            source=source,
            rationale=prev.get("ripple_reasoning", prev["baseline_fact"]),
        )
        if typ == "bounded_temporary":
            c.update(
                window_start=prev["scope_start_date"],
                window_end=prev["scope_end_date"],
                temporary_evidence=c["trigger_evidence"].copy(),
            )
        for j, q in enumerate(c["qa_pairs"]):
            q["diagnostic_subtype"] = inverse[q["sub_type"]]
            q.setdefault("expected_action", TYPES[typ][1][j][1])
            key = f"{eid}.{j}"
            r = deepcopy(book[key])
            if typ == "bounded_temporary":
                question, a, b = PAIRS[eid]
                q.update(question=question, answer=[a, b][j])
                r = dict(
                    checkpoint=q["query_after_session"],
                    required=q["answer"] + " Accept equivalent wording.",
                    forbidden="Identifies the other phase's state as current: " + [b, a][j],
                )
            rubrics[key] = r
        cases.append(c)
    s["evolution_qa"] = cases
    return s, rubrics


def run():
    guard()
    original = {s["sample_id"]: s for s in read(SOURCE)}
    path = ROOT / "locomo3_minidev_v3.json"
    oldbook = read(ROOT / "locomo3_minidev_v3.rubric.json")
    require(sha(path) == oldbook["dataset_sha256"], "v3 SHA mismatch")
    for old in read(path):
        sid = old["sample_id"]
        s, book = upgrade(original[sid], old, oldbook["items"])
        folder = WORK / sid
        save(folder / "migrated.json", s)
        save(folder / "rubrics.json", book)
        hard = structure(original[sid], s, split="dev_upgraded")
        save(folder / "structure.json", hard)
        with ThreadPoolExecutor(5) as pool:
            audits = list(pool.map(lambda c: examine(original[sid], s, c, book), s["evolution_qa"]))
        topics = topic_review(s)
        save(folder / "review.json", dict(cases=audits, topics=topics))
        print(
            sid,
            [(c["evo_id"], r["issues"]) for c, r in zip(s["evolution_qa"], audits) if r["issues"]],
            flush=True,
        )


if __name__ == "__main__":
    run()
