"""Seeded annotation packets and separate private answer keys (no participant labels)."""
import json
import random
from collections import defaultdict
from common import OUT, save, sessions, turns, TYPES


def export(samples, folder, n=50, seed=1501):
    rng = random.Random(seed)
    groups = defaultdict(list)
    by_id = {s["sample_id"]: s for s in samples}
    for s in samples:
        for c in s["evolution_qa"]:
            groups[c["evo_type"]].append((s["sample_id"], c))
    if n % 5 or any(len(groups[t]) < n // 5 for t in TYPES):
        raise ValueError("insufficient cases for stratified packet")
    selected = [r for t in TYPES for r in rng.sample(groups[t], n // 5)]
    rng.shuffle(selected)
    iaa = []
    key = {}
    pool = defaultdict(list)
    blind = []
    blind_key = {}
    for i, (sid, c) in enumerate(selected, 1):
        sample = by_id[sid]
        idx = turns(sample)
        uid = f"I{i:03}"
        evidence = list(dict.fromkeys(c["baseline_evidence"] + c["trigger_evidence"]))
        iaa.append(
            dict(
                id=uid,
                sample_id=sid,
                conversation_evidence=[
                    dict(session=idx[x][0], speaker=idx[x][1]["speaker"], text=idx[x][1]["text"])
                    for x in evidence
                ],
                questions=[
                    {
                        "checkpoint": sample["conversation"][
                            q["query_after_session"] + "_date_time"
                        ],
                        "question": q["question"],
                    }
                    for q in c["qa_pairs"]
                ],
                annotator_gold_action=None,
                annotator_answers=None,
            )
        )
        key[uid] = {
            "evo_id": c["evo_id"],
            "gold_action": c["gold_action"],
            "answers": [q["answer"] for q in c["qa_pairs"]],
        }
        for g in c["stage_evidence"]:
            for x in g["evidence"]:
                pool[c["evo_type"]].append((sid, x))
    chosen = []
    for values in pool.values():
        rng.shuffle(values)
    while len(chosen) < n // 2 and any(pool.values()):
        for t in TYPES:
            if pool[t] and len(chosen) < n // 2:
                chosen.append(pool[t].pop())
    originals = set()
    for sid, x in chosen:
        s = by_id[sid]
        n_s, t = turns(s)[x]
        options = [
            r
            for r in s["conversation"][f"session_{n_s}"]
            if "_inj_" not in r["dia_id"]
            and r["speaker"] == t["speaker"]
            and (sid, r["dia_id"]) not in originals
        ]
        if not options:
            raise ValueError("missing matched original")
        r = rng.choice(options)
        originals.add((sid, r["dia_id"]))
        for row, label in [(t, "injected"), (r, "original")]:
            blind.append(({"speaker": row["speaker"], "text": row["text"]}, label))
    if len(blind) != n:
        raise ValueError("insufficient distinct injected turns for balanced blind packet")
    rng.shuffle(blind)
    for i, (row, label) in enumerate(blind, 1):
        uid = f"N{i:03}"
        row.update(id=uid, naturalness_1_to_5=None, guessed_origin=None)
        blind_key[uid] = label
    folder.mkdir(exist_ok=True, parents=True)
    for name, rows in [(f"iaa_{n}_packet", iaa), (f"naturalness_blind_{n}", [r for r, _ in blind])]:
        (folder / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    save(folder / "private_keys.json", {"iaa": key, "naturalness": blind_key})
