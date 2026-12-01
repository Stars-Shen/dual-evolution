"""Deterministic stratified expert review and length-matched blind naturalness samples."""
import json
from collections import defaultdict
from pathlib import Path
import random
import re
from common import TYPES, sessions, turns, save


def jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def human_packets(dataset, directory, seed=151):
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    groups = defaultdict(list)
    for sample in dataset:
        for case in sample["evolution_qa"]:
            groups[case["evo_type"], sample["split"]].append((sample, case))
    panel = []
    for typ in TYPES:
        for split, n in (("unseen_test", 7), ("dev_upgraded", 3)):
            panel.extend(rng.sample(groups[typ, split], n))
    rng.shuffle(panel)
    expert = []
    for i, (s, c) in enumerate(panel, 1):
        last = max(int(q["query_after_session"][8:]) for q in c["qa_pairs"])
        conv = s["conversation"]
        context = [
            dict(session=n, date=conv[f"session_{n}_date_time"], turns=conv[f"session_{n}"])
            for n in sessions(s)
            if n <= last
        ]
        expert.append(
            dict(
                id=f"I{i:03}",
                sample_id=s["sample_id"],
                split=s["split"],
                case_id=c["evo_id"],
                category=c["evo_type"],
                context=context,
                questions=c["qa_pairs"],
                gold_action=c["gold_action"],
                baseline_evidence=c["baseline_evidence"],
                trigger_evidence=c["trigger_evidence"],
                annotator_action=None,
                annotator_answers=None,
            )
        )
    jsonl(directory / "iaa_50_packet.jsonl", expert)
    pools = defaultdict(list)
    injected = []
    for s in dataset:
        for k, (n, t) in turns(s).items():
            length = len(re.findall(r"\S+", t["text"]))
            row = (s["sample_id"], k, t["text"], length, t["speaker"])
            if "_inj_" in k:
                injected.append(row)
            else:
                pools[length].append(row)
    rng.shuffle(injected)
    used = set()
    paired = []
    for row in injected:
        sid, id_, txt, length, sp = row
        options = [x for x in pools[length] if x[2] not in used and x[2] != txt]
        if not options or txt in used:
            continue
        preferred = [x for x in options if x[0] == sid and x[4] == sp]
        other = rng.choice(preferred or options)
        used.update([txt, other[2]])
        paired.extend([(row, "injected"), (other, "original")])
        if len(paired) == 100:
            break
    assert len(paired) == 100
    rng.shuffle(paired)
    blind = []
    key = {}
    for i, ((sid, k, txt, length, sp), label) in enumerate(paired, 1):
        code = f"N{i:03}"
        blind.append(dict(id=code, text=txt, naturalness=None, source_guess=None))
        key[code] = dict(source=label, sample_id=sid, dia_id=k, words=length)
    jsonl(directory / "naturalness_blind_50.jsonl", blind)
    path = directory / "naturalness_blind_50_key.json"
    save(path, key)
    path.chmod(0o600)
