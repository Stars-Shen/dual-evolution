"""Verify possible entirely original ripple replacements using both independent evidence views."""
from phase2 import *
from copy import deepcopy


def screen(s):
    sid = s["sample_id"]
    folder = WORK / sid / "native-review"
    packet = dict(
        original_observations=evidence_index(s),
        original_events=summaries(s),
        already_reviewed=read(WORK / sid / "plans.json").get("native_search", []),
    )
    rule = """Look specifically for a naturally occurring pair already present in this original conversation. One early state/routine/explicit norm and a separate later event must JOINTLY entail a qualitative changed consequence without the later event directly saying that consequence. Strict logical requirement, not a guess about free time or income, no arithmetic/counting, no direct semantic correction. A genuinely dated obligation conflicting with a documented trip, a component required for a habit but lost, or a later condition activating an earlier expressly stated rule can work. The question targets only the early practice at the checkpoint; it must not reveal the later event. Original observations are just a search index; identify exact IDs for source verification. Do not invent any detail. Return JSON with candidates (array of at most two fully defensible proposals) and searched (concrete promising alternatives rejected and why). Use [] if none meet this standard. Candidate keys: topic_slot,target_speaker,entities,baseline_fact,baseline_ids,trigger_ids,rationale,questions. Exactly one questions entry with question,answer,session (integer),required,forbidden. Avoid proposals whose best answer is simply unknown."""
    proposals = ask("independent-native-" + sid, rule, packet, 3500)
    save(folder / "search.json", proposals)
    cases = []
    for i, d in enumerate(proposals.get("candidates", [])[:2]):
        d.update(stages=[], source_type="naturally_mined")
        try:
            row, b = compile_sample(s, [dict(type="implicit_ripple")], [d])
            c = row["evolution_qa"][0]
            result = examine(s, row, c, b)
        except (TypeError, KeyError, ValueError, IndexError) as exc:
            result = dict(issues=[str(exc)])
        cases.append(dict(draft=d, audit=result))
    save(folder / "checks.json", cases)
    print(sid, len(cases), [i for i, c in enumerate(cases) if not c["audit"]["issues"]], flush=True)


if __name__ == "__main__":
    guard()
    ss = {s["sample_id"]: s for s in read(SOURCE)}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda sid: screen(ss[sid]), IDS))
