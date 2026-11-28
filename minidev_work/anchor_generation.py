from pipeline import *

BRIEFS={
'conv-41':dict(topic_slot='pet_companion_routine',target_speaker='John',baseline_session='session_6',trigger_session='session_17',trigger_evidence=['D17:1'],design="In session6 insert a natural TWO-turn exchange establishing John's stable habit of taking Max to the creek every morning before breakfast. Do not introduce any impending loss, health issue, or explicit future update. The real later death of Max (D17:1) implicitly makes that exact companion-dependent routine impossible, without mentioning the creek/morning walk/breakfast. QA after17 must ask about the morning creek outing and answer that Max cannot accompany him anymore; no new companion is established. Do not assert John stopped walking by himself. Preserve later historical recollections of camping with Max."),
'conv-48':dict(topic_slot='local_social_appointment',target_speaker='Jolene',baseline_session='session_10',trigger_session='session_27',trigger_evidence=['D27:1'],design="In session10 insert TWO natural turns establishing Jolene has a standing IN-PERSON Friday morning coffee meetup with a local friend at a cafe by her home in Boston. Make the location Boston explicit so later travel to Phuket cannot be confused with a nearby outing. No current source gives a conflicting hometown; check this. Later native D27:1 reports a few-week retreat in Phuket beginning the previous weekend; the original later Thailand followups and return at30 corroborate absence. QA cut27 asks whether the standing local Friday coffee can go ahead in person that week, requiring integration of Boston routine with the away-for-weeks event. Answer that her usual in-person Boston meetup cannot take place while she is away at the Phuket retreat; no replacement arrangement is stated. Do NOT invent a cancellation, remote meetup, substitute companion, flight home, or actual continued Boston attendance. Do NOT inject anything about travel or future retreat in the baseline exchange; the trigger must be wholly original.")}
PROMPT='''You are creating an event-anchored implicit ripple case for a LoCoMo benchmark,
explicitly authorized by its designer. Generate ONE case from the supplied brief. ONLY the
baseline is synthetic: insert one natural 2-turn exchange in the specified first-half session
establishing the old habit. Use a real, untouched second-half event as trigger. The real
trigger turn must NOT mention or explicitly cancel the old habit. The connection must be
logically unambiguous and require integrating facts across domains. Entity names may link
facts, but avoid copying words from the later event into the old habit. Scan original context
for any contradictions. Do not add new trigger events, closures, moves or causal updates.
Use casual contractions matching the scene, no By the way/Speaking of which, no essay prose.
Find a natural insertion anchor BEFORE farewells; preserve immediate original conversational
flow. Return JSON {"case":{
"evo_id":"<sample_id>_ripple_02","evo_type":"implicit_ripple","source":"event_anchored",
"target_speaker":"...","topic_slot":"...","baseline_fact":"...","baseline_evidence":[],
"earlier_session":"session_N","baseline_injected_turns":[
{"session":"session_N","after_dia_id":"D...","speaker":"...","text":"..."},
{"session":"session_N","after_dia_id":"same anchor","speaker":"...","text":"..."}],
"trigger_event":"...","trigger_session":"session_M","trigger_evidence":["D..."],
"gold_action":"RIPPLE_UPDATE","ripple_reasoning":"...",
"qa_pairs":[{"sub_type":"implicit_consequence","query_after_session":"session_M",
"question":"...","answer":"..."}]
}}. baseline_evidence IDs will be assigned by script; leave empty. No evidence fabrication.
INPUT:\n'''

def run(s):
 sid=s['sample_id']
 c=context(s)
 for row in c['sessions']:row.pop('observations',None)
 r=ask(sid+'-B-anchored',PROMPT+json.dumps({'brief':BRIEFS[sid],'original':c},ensure_ascii=False),9000,'medium')
 save(WORK/(sid+'-B-anchored.json'),r)

if __name__=='__main__':
 samples=[s for s in json.loads((ROOT/'locomo3_source.json').read_text()) if s['sample_id'] in BRIEFS]
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,samples))
