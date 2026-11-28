from pipeline import *
s=next(s for s in json.loads((ROOT/'locomo3_source.json').read_text()) if s['sample_id']=='conv-41')
prompt='''Generate ONE event-anchored implicit ripple case, replacing a rejected ambiguous
natural work-schedule case. The user permits synthetic FIRST-HALF old habits constrained
by untouched SECOND-HALF real major events, labeled source="event_anchored".
Use session12 for a short TWO-turn exchange establishing Maria's home restriction/habit:
she tells visitors not to bring dogs because her current rental lease prohibits dogs in
her flat and runs until March 2024. Natural casual wording; don't mention any future adoption.
Trigger: original D30:1-D30:3 in session30, where Maria reports adopting Coco and the puppy
being there to greet her when she comes home. Verify exact trigger IDs in supplied source.
This creates a clear housing-permission conflict with the earlier rule, but DOES NOT prove
that the lease was cancelled, a waiver obtained, Maria moved, or that she will be evicted.
The gold answer should identify the need to reconcile Coco living at home with the no-dogs
lease; permission/lease change is NOT stated. Test the earlier housing constraint, not dog
ownership alone. No synthetic trigger or explicit later mention of the old housing rule.
This is different from John's pet-companion case (Max's death) and Maria's temporary game-
night venue (floor repairs). Choose a suitable session12 anchor before farewells without
breaking a question-answer pair. Return JSON {"case":{evo_id:"conv-41_ripple_01",
evo_type:"implicit_ripple",source:"event_anchored",target_speaker:"Maria",
topic_slot:"housing_restrictions",baseline_fact:"...",baseline_evidence:[],
earlier_session:"session_12",baseline_injected_turns:[{session,after_dia_id,speaker,text},...],
trigger_event,trigger_evidence,trigger_session:"session_30",gold_action:"RIPPLE_UPDATE",
ripple_reasoning,qa_pairs:[{sub_type:"implicit_consequence",query_after_session:"session_30",
question,answer}]}}. English only. Use concise natural QA, no answer leakage.
Return an error instead of a case if you identify a source contradiction preventing this.
ORIGINAL:\n'''
r=ask('conv-41-B-housing-anchored',prompt+json.dumps(s['conversation'],ensure_ascii=False),10000,'medium')
save(WORK/'conv-41-B-housing-anchored.json',r)
if 'case' in r:
 n=json.loads((WORK/'conv-41-native.json').read_text());n[0]=r['case'];save(WORK/'conv-41-native.json',n)
