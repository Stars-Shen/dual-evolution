from pipeline import *
s=next(s for s in json.loads((ROOT/'locomo3_source.json').read_text()) if s['sample_id']=='conv-41')
prompt='''Strictly assess and, ONLY if sound, generate one NATURAL implicit ripple case.
An earlier proposed D19:18 regular work hours -> D25:1 new job case was rejected because
new job doesn't imply changed hours and the original schedule wasn't explicitly employer-
specific. We need a logically necessary indirect constraint, not wishful quota filling.
Consider instead the original later JOB LOSS at D28:1, with D28:3-D28:5 job search as context,
and earlier paid-work routine at D19:2/D19:18 (verify IDs). Losing current employment would
make an old employed regular-hours routine unsafe to treat as a current paid-work commitment;
it does NOT mean John has no schedule, is free all day, or definitely worked the same role
before and after D25. Can a carefully scoped QA legitimately test this without assuming
unestablished employer identity? Review ALL intermediate original turns and reject if not.
The user permits >=1 session gap and explicit events causing indirect constraints, but the
trigger turn must not mention the old habit, and simple explicit updates cannot masquerade
as ripple. Old baseline and trigger MUST both be original. Do not add dialogue.
Return JSON {"accepted":true_or_false,"reason":"...","case":null_or_case} using the
usual schema: evo_id conv-41_ripple_01, evo_type implicit_ripple, source natural,
target_speaker John, topic_slot employment_schedule, baseline_fact, baseline_evidence,
earlier_session, trigger_event, trigger_evidence, trigger_session, gold_action RIPPLE_UPDATE,
ripple_reasoning, qa_pairs:[{sub_type:implicit_consequence,query_after_session,question,answer}].
Do not include an earlier 'new job' as trigger: it is not sufficient. A correct answer must
express only a necessary constraint, not speculate on unemployment benefits or severance.
ORIGINAL:\n'''
r=ask('conv-41-B-loss-refinement',prompt+json.dumps(s['conversation'],ensure_ascii=False),10000,'medium');save(WORK/'conv-41-B-loss-refinement.json',r)
