from pipeline import *

RULES='''The user has explicitly revised the benchmark criteria. Mine TWO good implicit
ripple cases per conversation. The earlier fact and later real event may be >=1 session
apart (different sessions). Do NOT mix in explicit updates directly announcing the old
fact changed. You may use an explicit major life event causing a necessary CROSS-DOMAIN
constraint or real-world conflict with an earlier habit; the trigger turn must NOT mention
that habit, and avoid obvious surface-word overlap between habit and event (entity names
needed to link them are fine). No speculative lifestyle inference, no implicit assumption
that separate unnamed projects/people/retreats are identical. Quantities can be derived
only when earlier quantities and later additions are genuinely evidenced, not explicitly
recounted by the trigger. An old location-dependent measurement must not be blindly reused
at a new location. The question must require integrating earlier evidence with the event.
Consider ALL original turns, particularly fewer-than-3-session gaps excluded before.
Need TWO different broad topics. Keep valid prior candidates where possible, improve QA
to avoid leading questions or providing the baseline in the question. Use source="natural".
If fewer than two genuine cases exist, report shortfall rather than inventing anything.
Return the Prompt B candidates schema and shortfall_reason. Do not synthesize turns here.
'''

def run(s):
    sid=s['sample_id']
    prior=json.loads((WORK/(sid+'-native.json')).read_text())
    r=ask(sid+'-B-relaxed',RULES+'\nSCHEMA:\n'+PROMPT_B[PROMPT_B.index('Return JSON'):PROMPT_B.index('INPUT:')]+'\nINPUT:\n'+json.dumps({'prior_candidates':prior,'original':context(s)},ensure_ascii=False),13000,'medium')
    save(WORK/(sid+'-B-relaxed.json'),r)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,json.loads((ROOT/'locomo3_source.json').read_text())))
