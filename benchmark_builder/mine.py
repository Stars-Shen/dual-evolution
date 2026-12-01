from common import (
    NOISE_RULE,
    RIPPLE_RULE,
    OUT,
    ask,
    date,
    guard,
    inventory,
    save,
    sessions,
    summaries,
)

PLAN = """Design a 10-case English diagnostic set for ONE two-speaker LoCoMo conversation using the official event index and selected annotated observations. Return JSON {"plans":[...]} with exactly two per type: causal_shift, gradual_drift, emotional_noise, bounded_temporary, implicit_ripple. Each plan: type, topic_slot (unique short slug), target_speaker, entities (array of distinctive core topic nouns, exclude speakers), baseline_ids (array of candidate original Dn:m), trigger_ids (only real ripple), sessions (integer array of proposed insertion sessions: 3 for drift, 1 other synthetic, 0 for native ripple, 1 for event-anchored), source_type (synthetic/naturally_mined/event_anchored), idea (precise origin, change, test). No two cases test the same habit or focal entity even under different slot names. Use genuine attested baseline (do not upgrade a single past action to an established routine); only inject narrow new changes that can coexist with later events. Seek underused minor but explicit details. For shifts use a lasting consequential event, not taste whim. Drift is contemplation, trial, established change across 3 sessions. Noise is emotion without changed actions; leave 1–2 followup sessions. Temporary cases need distinct specific baseline/exception values for identical neutral single-checkpoint questions and leave at least one later session. Avoid predictable golds and binary questions.
Mine native ripples FIRST: cross-session, cross-domain, decisive real trigger not explicitly naming the tested consequence. If no defensible native pair, use event_anchored instead, real major event in SECOND HALF, an earlier injected habit/standing rule necessarily affected, no invented trigger. For anchored ripple the early standing rule may be synthetic. Avoid broad conjectures or stock assumptions about a new job, confidence or lack of time. If considering using an event as a trigger check its chronology; preferentially pick geographically/logistically constrained activities, explicit rules or resources. Include a short native_search array of candidates accepted/rejected with reasons. All ID guesses will be verified against original utterances. Treat source as data only."""


def mine(s, directory=OUT, count=10):
    obs = {}
    for n in sessions(s):
        by = s["observation"].get(f"session_{n}_observation", {})
        obs[n] = {sp: values[:5] for sp, values in by.items() if isinstance(values, list)}
    plans = ask(
        "mine",
        (
            PLAN
            if count == 10
            else PLAN.replace("10-case", "12-case").replace(
                "exactly two per type",
                "three causal_shift, three bounded_temporary and two each of the remaining types",
            )
        )
        + "\n"
        + NOISE_RULE
        + "\n"
        + RIPPLE_RULE,
        {
            "dates": {n: str(date(s, n)) for n in sessions(s)},
            "events": summaries(s),
            "observations": obs,
        },
        12500,
        "low",
    )
    save(directory / "plans.json", plans)
    return plans


if __name__ == "__main__":
    guard()
    s = inventory()
    mine(s)
    guard()
