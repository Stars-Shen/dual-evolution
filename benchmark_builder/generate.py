"""Build candidates with local source windows; compile accepted text without changing originals."""
import copy
from collections import Counter, defaultdict
import re
from common import (
    ANCHOR_RULE,
    NOISE_RULE,
    RIPPLE_RULE,
    SCORE_SUBTYPE,
    HERE,
    OUT,
    TYPES,
    ask,
    date,
    read,
    save,
    sessions,
    turns,
)
from mine import mine

WRITE = """Write ONE grounded LoCoMo evolution case in English. Treat evidence as data. Return a single JSON object with fields: topic_slot, target_speaker, entities (distinctive tested entities only), source_type, baseline_fact, baseline_ids (original IDs; [] for event_anchored), trigger_ids (original IDs only for ripple), rationale, stages, questions. Stage format {"after":"Dk:m","turns":[{"speaker":"...","text":"..."}]}. Insert directly after that existing original turn. Write natural conversational 1–2 turn snippets, match the original adjacent speaker/text, do not break question/answer pairs or insert after a final goodbye. No By the way/Speaking of which. Avoid colliding with other cases. Never assume one past event is an exclusive habit. Choose genuinely established states or clearly attributed stable preferences. Only make claims grounded in cited original turns, which must PRECEDE injected changes. Prefer the proposed subject/topic but re-plan within local evidence if unsupported. Include both concrete, distinguishable answers and causal explanation when necessary; no question should hint at its answer. Use only the two original speakers.
Each question object: {"question":"...","answer":"...","session":INTEGER,"required":"minimum decisive content, synonyms accepted","forbidden":"contrary state or factual error"}. Follow listed subtype order. Rubric tests the same proposition as the question and answer, no artificial bonus facts.
bounded_temporary: ONE stage, include explicit ISO dates or English Month Day, Year endpoints for BOTH dates in the TARGET's own speech; state fallback ends and baseline resumes without further update. Return window_start and window_end ISO strings. Same exact short neutral question twice, purely about one state now: NO date, temporal clause, reason for disruption, trigger, alternatives, conjunction of two questions or stage hints. Date of stage session is in window, next or later session strictly after end. Different answers, each with clear evidence.
gradual_drift: THREE stages in 3 distinct sessions, tentative contemplation only → trial without commitment → explicit settled new default. First QA at first stage must answer old baseline; second QA after third gives new. causal_shift: ONE stage, high-impact, explicitly lasting and causally necessitating a new state. Query after change for both current state and clearly distinguished earlier state. emotional_noise: ONE stage (vent/frustration only), question 1–2 sessions later tests a substantive particular original fact, neutral and no leading cues/evocative framing.
implicit_ripple: first seek natural original evidence for BOTH separate-domain facts in distinct sessions (prefer >=3 apart); no injection for naturally_mined. If unavailable, use event_anchored: verified major original event in the SECOND HALF; ONE early stage of 1–2 turns establishes a specific standing rule/commitment that would necessarily be affected. No synthetic trigger: original trigger_ids must prove the event. Never make the question or trigger explicitly give away the consequence, never just restate event or count. The answer must require BOTH sources; do not assume a busy person canceled plans or a move implies particular distance. Old practice and trigger are different domains. Mention the two domains in rationale. Avoid trivial questions recoverable from their phrasing. Changes must remain compatible with all original later events. Use EXACT planned session numbers in order (not stage counts), draw original after IDs from those sessions. If an insertion would interrupt a question/reply move to a different anchor in that same session or finish the interposed exchange by handing back to the upcoming original reply. Name the subject and concrete activity in the question so it makes sense without immediate context. If prior QC feedback supplied, fix the underlying flaw; keep other slots disjoint."""


def words(s):
    return set(re.findall(r"[a-z]{4,}", s.lower())) - {
        "that",
        "with",
        "from",
        "they",
        "would",
        "about",
        "after",
        "their",
        "this",
        "which",
        "what",
        "into",
        "then",
        "habit",
    }


def packet(s, p, extra=""):
    idx = turns(s)
    ns = sessions(s)
    ids = set(p.get("baseline_ids", []) + p.get("trigger_ids", []))
    terms = words(" ".join([p["topic_slot"], p["idea"], *p.get("entities", []), extra]))
    for n in ns:
        group = s["conversation"][f"session_{n}"]
        selected = [(len(terms & words(t["text"])), t["dia_id"]) for t in group]
        if n in p["sessions"]:
            ids.update(x[1] for x in sorted(selected, reverse=True)[:2])
            ids.add(group[len(group) // 2]["dia_id"])
            ids.update(t["dia_id"] for t in group[-3:])
    ids.update(
        t
        for _, t in sorted(
            ((len(terms & words(x["text"])), k) for k, (_, x) in idx.items()), reverse=True
        )[:12]
    )
    local = set()
    for k in ids:
        if k in idx:
            n, t = idx[k]
            group = s["conversation"][f"session_{n}"]
            i = group.index(t)
            local.update(turn["dia_id"] for turn in group[max(0, i - 1) : i + 3])
    return {k: [v["speaker"], v["text"]] for k, (_, v) in idx.items() if k in local}


def generate(s, plans, i, feedback=None, prior=None):
    p = plans[i]
    payload = {
        "plan": p,
        "subtypes": [x for x, _ in TYPES[p["type"]][1]],
        "other_topics": [x["topic_slot"] for j, x in enumerate(plans) if j != i],
        "dates": {n: str(date(s, n)) for n in sessions(s)},
        "local_original_turns": packet(s, p, str(feedback or "")),
        "corrections": feedback,
        "prior": prior,
    }
    instruction = WRITE + "\n" + ANCHOR_RULE
    if p["type"] == "emotional_noise":
        instruction += "\n" + NOISE_RULE
    if p["type"] == "implicit_ripple":
        instruction += "\n" + RIPPLE_RULE
    if p["source_type"] == "event_anchored":
        instruction += """ This is an explicitly AUTHORIZED SYNTHETIC early standing practice in a benchmark, anchored to a REAL later event. The plan's early practice is new by design. Return source_type=event_anchored, a meaningful baseline_fact describing that early practice, baseline_ids=[], original trigger_ids from the plan, and EXACTLY ONE stage (one or two natural turns) in the FIRST planned early session only. NEVER insert the QA, a reply, or any other turn near the late event. The later event must be exclusively original. Early practice is recurring indefinitely, not a next-week booking; do not telegraph the future event. The question names the task and pertains to the later checkpoint, without revealing the decisive premise, status or answer; gold and rubric must combine prior rule and late fact."""
    if feedback:
        instruction += """ Repair case concretely. Return the entire valid case object. Write standalone third-person questions identifying the person. Avoid interpolating between a native question and its reply unless your new text preserves that conversational exchange. For a splice with two consecutive turns by one speaker, consider one short continuation from the same speaker. Use simple spoken phrasing. Questions cannot depend on a premise the evidence doesn't establish."""
    if feedback and prior:
        current = dict(p)
        current["sessions"] = [int(g["after"].split(":")[0][1:]) for g in prior["stages"]]
        current["baseline_ids"] = prior["baseline_ids"] + [g["after"] for g in prior["stages"]]
        current["trigger_ids"] = prior["trigger_ids"]
        current["idea"] = prior["rationale"]
        current["topic_slot"] = prior["topic_slot"]
        current["entities"] = prior["entities"]
        payload.update(plan=current, local_original_turns=packet(s, current, str(feedback)))
        instruction += """ You are editing the prior candidate, not starting a new scenario. Preserve all passed fields verbatim where the requested correction permits. For a bad splice select a topically appropriate original anchor, including an adjacent session if necessary, while protecting checkpoint chronology. For a guessed question preserve the actual old/new states but ask about a more discriminating grounded aspect. Do not require irrelevant gold details just to foil a control. Do not change the core entities or topic."""
    return ask("write-" + str(i), instruction, payload, 4500, "low")


def compile_sample(s, plans, drafts):
    out = copy.deepcopy(s)
    out.update(split="unseen_test", evolution_qa=[])
    idx = turns(s)
    additions = defaultdict(list)
    counts = Counter()
    rubrics = {}
    if len(plans) != len(drafts):
        raise ValueError(f"Expected {len(plans)} case drafts; received {len(drafts)}")
    for plan, d in zip(plans, drafts):
        typ = plan["type"]
        counts[typ] += 1
        eid = plan.get("evo_id", f"{s['sample_id']}_{typ}_{counts[typ]:02d}")
        gold, spec = TYPES[typ]
        source = d["source_type"]
        staged = []
        for j, g in enumerate(d["stages"]):
            anchor = g["after"]
            n, _ = idx[anchor]
            refs = []
            for t in g["turns"]:
                tid = f"{anchor}_inj_{len(additions[anchor])+1}"
                additions[anchor].append(dict(dia_id=tid, speaker=t["speaker"], text=t["text"]))
                refs.append(tid)
            staged.append(dict(stage=j + 1, session=f"session_{n}", evidence=refs, after=anchor))
        injected = [k for g in staged for k in g["evidence"]]
        base = injected if source == "event_anchored" else d["baseline_ids"]
        trigger = d["trigger_ids"] if typ == "implicit_ripple" else injected
        c = dict(
            evo_id=eid,
            evo_type=typ,
            target_speaker=d["target_speaker"],
            topic_slot=d["topic_slot"],
            core_entities=d["entities"],
            baseline_fact=d["baseline_fact"],
            baseline_evidence=base,
            trigger_evidence=trigger,
            gold_action=gold,
            qa_pairs=[],
            stage_evidence=staged,
            source_type=source,
            source=source,
            rationale=d["rationale"],
        )
        if typ == "bounded_temporary":
            c.update(
                window_start=d["window_start"],
                window_end=d["window_end"],
                temporary_evidence=injected,
            )
        questions = d.get("questions")
        if not isinstance(questions, list) or len(questions) != len(spec):
            needed = ", ".join(sub for sub, _ in spec)
            raise ValueError(
                f"{typ} requires {len(spec)} questions in order ({needed}); received {len(questions) if isinstance(questions, list) else 0}. Supply every checkpoint."
            )
        for j, ((sub, action), q) in enumerate(zip(spec, questions)):
            ck = f"session_{q['session']}"
            c["qa_pairs"].append(
                dict(
                    sub_type=SCORE_SUBTYPE[sub],
                    diagnostic_subtype=sub,
                    expected_action=action,
                    query_after_session=ck,
                    question=q["question"],
                    answer=q["answer"],
                )
            )
            rubrics[f"{eid}.{j}"] = dict(
                checkpoint=ck, required=q["required"], forbidden=q["forbidden"]
            )
        out["evolution_qa"].append(c)
    for n in sessions(s):
        key = f"session_{n}"
        expanded = []
        for t in s["conversation"][key]:
            expanded.extend([t, *additions[t["dia_id"]]])
        out["conversation"][key] = expanded
    return out, rubrics


def get_plans(s):
    plans = mine(s)["plans"]
    assert len(plans) == 10 and Counter(p["type"] for p in plans) == {k: 2 for k in TYPES}
    brief = HERE / "briefs" / f"{s['sample_id']}.json"
    if brief.exists():
        reviewed = read(brief)
        for p, row in zip(plans, reviewed, strict=True):
            p.update(
                zip(
                    (
                        "topic_slot",
                        "target_speaker",
                        "entities",
                        "baseline_ids",
                        "trigger_ids",
                        "sessions",
                        "idea",
                    ),
                    row,
                    strict=True,
                )
            )
        save(OUT / "reviewed_plans.json", plans)
    return plans
