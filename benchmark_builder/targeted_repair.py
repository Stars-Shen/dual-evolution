"""One local rewrite of a rejected case, with anchor alternatives and original quotes."""
from phase2 import *
from generate import words


def propose(s, p, old, problems, other):
    idx = turns(s)
    stage_ids = [g["after"] for g in old.get("stages", []) if g.get("after") in idx]
    evidence = [
        k for k in old.get("baseline_ids", []) + old.get("trigger_ids", []) + stage_ids if k in idx
    ]
    ranks = words(
        " ".join([p["topic_slot"], old.get("baseline_fact") or "", *p.get("entities", [])])
    )
    raw = [(len(ranks & words(v["text"])), k) for k, (_, v) in idx.items()]
    selected = set(evidence + [k for score, k in sorted(raw, reverse=True)[:10] if score])
    ns = {idx[k][0] for k in stage_ids}
    for n in list(ns):
        ns.update(j for j in (n - 1, n + 1) if j in sessions(s))
    for n in ns:
        g = s["conversation"][f"session_{n}"]
        selected.update(x["dia_id"] for x in g[-4:])
    local = {}
    for k in sorted(selected):
        n, t = idx[k]
        g = s["conversation"][f"session_{n}"]
        i = g.index(t)
        for x in g[max(0, i - 2) : i + 3]:
            local[x["dia_id"]] = [x["speaker"], x["text"]]
    prompt = """Edit the supplied benchmark candidate, addressing the concrete failed checks. Return the complete corrected draft in exactly the input JSON schema. Preserve EVERY passing part wherever possible: for an awkward splice only move the anchor or change the few words needed to bridge to adjacent turns; preserve the original QA, baseline, names and life change. Use nearby sessions only if all checkpoint rules are still satisfied. If old dialogue answers an original question, wait until after the answer. At an open session end briefly link the new clause to the previous specific topic. Avoid dry news announcements and standalone generic transitions. Correct any mistaken subject, impossible chronology or unsupported fact. A synthetic case may freely invent the LATER event; only its ORIGINAL baseline must be cited and supported. For an anchored ripple the EARLY routine may be synthetic and the late trigger must be original. If the reviewer found a no-memory guess, rewrite the question as a meaningful specific query with grounded discriminating details; if that is impossible, choose another baseline or new state within type. For emotional noise keep the surface reversal in the target speaker's OWN words (not simply an obstacle); no same-exchange reaffirmation of that preference. A response acknowledging the speaker's feelings is okay provided it does not restate the baseline. Ask third-person questions about the named person. For bounded, use exactly the same single question about a state, avoiding during/while/when/after/before/still/usually/why/date/dual-time cues. Set the in-scope checkpoint inside the explicit uttered window and the post checkpoint after. Aim for specific answers with low default guessability. For ripples prefer a qualitative standing rule with two real alternatives; the trigger implicitly determines current eligibility/option, not proof that the person completed an imagined action. Ask about the early task and its current eligibility; avoid all event clues. If a native pair is unsupported or one side entails the gold, replace with an event-anchored case and provide original trigger IDs. Core assignment, counts, e.g. one emotional QA, remain fixed. Never return empty questions/stages as a way to decline a synthetic design."""
    result = ask(
        "focused-repair-" + s["sample_id"],
        prompt
        + "\nThe TOP-LEVEL output keys must be topic_slot, target_speaker, entities, source_type, baseline_fact, baseline_ids, trigger_ids, rationale, stages, questions (and window_start/window_end for bounded). Return the edited prior object itself, never the input envelope or an explanation. Only session numbers in the original timeline are valid."
        + "\n"
        + ANCHOR_RULE
        + "\n"
        + (
            NOISE_RULE
            if p["type"] == "emotional_noise"
            else RIPPLE_RULE
            if p["type"] == "implicit_ripple"
            else ""
        ),
        dict(
            type=p["type"],
            subtypes=TYPES[p["type"]][1],
            prior=old,
            failures=problems,
            reserved=other,
            original_local_turns=local,
            session_dates={n: str(date(s, n)) for n in sessions(s)},
            additional_original_facts=evidence_index(s)[::3]
            if p["type"] == "implicit_ripple" or any("guessed" in e for e in problems)
            else [],
        ),
        5500,
    )
    if "source_type" not in result:
        for key in ("prior", "draft", "case", "revised_case"):
            if isinstance(result.get(key), dict) and "source_type" in result[key]:
                return result[key]
    return result
