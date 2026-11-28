from pipeline import *

GUIDANCE = '''Review the previous candidates critically and try a second exhaustive search.
The latest-test-outcome QA is a DIRECT update, so reject it. Return only genuinely INDIRECT
consequences of events. A precise qualification of an earlier fact's scope can count as a
constraint (e.g. do not reuse a former workplace's schedule after job loss), but never infer
new schedules/free time/jobs without evidence. An event itself may be explicitly announced;
it is the downstream earlier logistical fact that must not have been explicitly cancelled.
Consider supporting artifacts/arrangements becoming inapplicable when an event is cancelled,
but only if both the earlier artifact/arrangement and the later event can be reliably linked.
Do not relax the >=3-session gap. Prefer two independent broad topics. Do NOT fill a quota
with speculation. Report any remaining shortage. Questions should be natural, not leading,
and must require BOTH the baseline and triggering evidence, not just the trigger alone.
Return the same candidates and shortfall_reason schema as Prompt B.
'''

def run(s):
 old=json.loads((WORK/(s['sample_id']+'-B.json')).read_text())
 r=ask(s['sample_id']+'-B-second',PROMPT_B.split('INPUT:')[0]+GUIDANCE+'\nINPUT:\n'+json.dumps({'previous':old,'original':context(s)},ensure_ascii=False),16000)
 save(WORK/(s['sample_id']+'-B-second.json'),r)

samples=json.loads((ROOT/'locomo3_source.json').read_text())
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,[s for s in samples if s['sample_id']!='conv-47']))
