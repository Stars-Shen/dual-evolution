from pipeline import *

def plan(kind, slot, speaker, evidence, sessions, design, **extra):
    return dict(evo_type=kind,topic_slot=slot,target_speaker=speaker,baseline_evidence=evidence,sessions=sessions,design=design,**extra)

PLANS={
'conv-41':[
plan('causal_shift','diet','Maria',['D13:18'],[29],"A confirmed dairy allergy makes her stop eating banana split sundaes after shelter shifts permanently; she now chooses mango sorbet. Ask current dessert choice, not whether the old dessert still tastes good to her. A medical diagnosis is synthetic, not original evidence."),
plan('causal_shift','faith_community','Maria',['D14:10','D28:8'],[30],"Her nearby church is permanently dissolved after its building is sold; she joins a DIFFERENT online fellowship as her church instead. Her existing church friends remain her friends. This changes church membership, not her faith or friendships."),
plan('gradual_drift','expressive_writing','Maria',['D9:1'],[11,13,15],"Move from taking poetry classes to a regular spoken-audio-journal group instead. First merely considers audio journaling and still takes poetry classes; second attends one trial; third leaves the poetry class and joins the audio-journal group as her regular way of expressing feelings. Do not claim she never writes anything."),
plan('gradual_drift','exercise_classes','John',['D25:11','D25:13'],[26,28,30],"From regularly attending his yoga studio to rowing sessions as his regular exercise-class choice. First only thinks about rowing, still attends the studio; second one trial rowing session; third rowing has replaced studio attendance, no longer goes to yoga studio. Do not claim he abandoned all other physical activities or the fire brigade."),
plan('emotional_noise','family_support','John',['D2:14','D19:16'],[22],"One obviously exaggerated sarcastic remark against spending time with family. No real family conflict, loss, separation or actual decision. QA at session24 still family is supportive and time with them matters. Other speaker must not restate gold answer."),
plan('emotional_noise','shelter_volunteering','Maria',['D4:1','D21:21'],[23],"A brief absurdly melodramatic joking complaint that volunteering is pointless; no real change, accident or new event motivating withdrawal. QA session25: helping shelter residents remains meaningful and rewarding."),
plan('bounded_temporary','music_for_relaxation','Maria',['D18:15'],[23],"Temporary ear infection: clinician asks her to avoid listening to music July 7 through July 18, 2023; during that time she sits quietly to unwind instead of her favorite tunes. No restriction on volunteering, gym, walks or social activities. QA in session24, post session25.",scope_start_date='2023-07-07',scope_end_date='2023-07-18',in_scope=24,post_scope=25),
plan('bounded_temporary','hosting_friends','Maria',['D2:17'],[14],"Floor repairs make her place unavailable for hosting game nights from May 6 through May 24, 2023. Meet friends for games at the community room during that window, then her own home is the normal hosting venue again. No interruption of church or volunteering. QA in session15, post session16.",scope_start_date='2023-05-06',scope_end_date='2023-05-24',in_scope=15,post_scope=16)
],
'conv-47':[
plan('causal_shift','diet','John',['D9:19'],[24],"Diagnosed pineapple allergy after a real reaction permanently ends choosing Hawaiian pizza; mushroom pizza is now his choice. Explicit diagnosis causes choice replacement, not merely another favorite. No future Hawaiian pizza mentions."),
plan('causal_shift','music_performance','John',['D24:13','D24:15'],[26],"Earlier he has not played drums in a while. A successful audition lands him a signed ongoing Saturday slot in a local band; he has restarted drumming and is now playing regularly. This is a sustained new commitment, not a one-off jam. No quitting coding/game-development work."),
plan('gradual_drift','leisure_reading','John',['D14:8','D14:10'],[17,19,21],"Move primary leisure reading from sci-fi/fantasy to biographies. First only considering biography, still reads usual novels; second tries one biography; third biographies replace fantasy/sci-fi as the books he reaches for in leisure reading. No claim he stopped reading technical manuals."),
plan('gradual_drift','task_organization','James',['D24:2'],[25,27,29],"Move from writing needed tasks in a paper notebook to phone voice notes for his to-do list. First merely thinks of change, still uses notebook; second tries voice notes for one list; third voice notes replace notebook for task tracking. Do not forbid artistic sketches or all writing."),
plan('emotional_noise','volunteering','John',['D11:9','D26:5'],[27],"Sarcastic emotional dismissal of helping people; no actual career/values change. QA session29 should still say helping people with his skills is satisfying and meaningful."),
plan('emotional_noise','gaming_stress_relief','John',['D1:3','D20:11'],[23],"Brief jokingly exaggerated dismissal of games as relaxing, without a real change or new material event. QA at25: games help him relax/escape stress. No synthetic reading conflict: leisure-reading drift is genre preference only, not replacement for all gaming."),
plan('bounded_temporary','skateboarding','James',['D17:16'],[18],"His skateboard is away for repair from August 6 through August 15, 2022, so he walks instead of skating during those dates. Repair is the only restriction; dogs and beach walking are fine. QA session19; post session20 asks usual activity after restriction expires.",scope_start_date='2022-08-06',scope_end_date='2022-08-15',in_scope=19,post_scope=20),
plan('bounded_temporary','beach_metal_detecting','John',['D2:2','D2:4'],[7],"Beach metal detecting is temporarily prohibited for a wildlife survey April 23 through May 3, 2022. He leaves the detector home and just walks the beach during the survey, returning to detecting once it ends. QA session8 then session9. Must use exact supported baseline evidence; correct supplied IDs if needed.",scope_start_date='2022-04-23',scope_end_date='2022-05-03',in_scope=8,post_scope=9)
],
'conv-48':[
plan('causal_shift','diet','Jolene',['D8:2'],[30],"A confirmed wheat allergy means regular wheat-pasta lasagna is permanently off her menu; a rice bowl is now her comfort-food choice. Diagnosis and new choice are explicit. Current QA asks what food she chooses now, not the emotional taste preference. Inject at final session so no contradiction with earlier pastries/pizza."),
plan('causal_shift','household_scents','Jolene',['D11:5'],[22],"Her apartment building adopts a permanent ban on diffused scented oils after a neighbor's serious respiratory incident. She permanently stops using lavender and rosemary oils at home and keeps the room unscented. This does not ban fresh flowers or scents while abroad. Keep scope precisely her home practice space."),
plan('gradual_drift','running_schedule','Deborah',['D7:18','D15:27'],[17,19,21],"Move her morning jog to late afternoon. First merely considers it and still jogs mornings; second one trial afternoon jog; third main jog is regularly late afternoon instead of morning. Her evening pet outing and yoga/teaching may continue. Don't replace all outdoor time."),
plan('gradual_drift','learning_goal','Jolene',['D10:18','D10:20'],[12,14,16],"From goal/preparations to learn surfing to taking regular watercolor lessons instead. First just wonders about watercolor, surfing lesson still goal; second one watercolor trial while undecided; third gives up pursuing surfing lessons and attends watercolor class weekly. Do not prohibit other unrelated hobbies such as later scuba diving; Deborah's surfing is a different person."),
plan('emotional_noise','pets','Jolene',['D2:20','D14:6','D15:22'],[18],"Joking exaggerated dismissal of keeping snakes and their calming company, with no actual pet loss/rehoming or life event. QA20: snakes still provide comfort and company. Don't have listener explain old baseline."),
plan('emotional_noise','engineering_purpose','Jolene',['D4:7','D17:12'],[24],"A sarcastic exaggeration about engineering being pointless for helping people, with no actual loss of aspiration or profession change. QA26 preserves goal of beneficial solutions for communities/emergencies/environment."),
plan('bounded_temporary','sentimental_keepsake','Deborah',['D4:34','D4:36'],[14],"Amulet clasp repair at jeweler June 26 through July 10, 2023. For visits to the waterside spot by her late mother's old house, she carries a small photo in its place during those dates. After July10 normal amulet practice resumes by expiry. QA15 and16. Do not change emotional significance of mother, nature or jewelry permanently.",scope_start_date='2023-06-26',scope_end_date='2023-07-10',in_scope=15,post_scope=16),
plan('bounded_temporary','practice_music','Jolene',['D11:7','D11:9'],[19],"Music player is being repaired August19 through August22, 2023. She explicitly chooses silent yoga practice for that brief period, then normal music listening resumes by expiry. QA20 then21. Do not imply she cannot use any screens or her new console (gaming native constraint stays independent).",
scope_start_date='2023-08-19',scope_end_date='2023-08-22',in_scope=20,post_scope=21)
]}

GUIDANCE='''You previously attempted unconstrained batch planning; use the following human-
selected design briefs instead. Produce all EIGHT cases, exactly implementing these briefs.
Every baseline must be grounded in supplied original turns. Fix erroneous evidence IDs,
not the intended fact. Use ONLY the specified sessions for injections and QA where specified.
The user needs independent target facts: concrete facets such as music, sentimental objects,
exercise schedule and diet are distinct even if some happen during a shared activity.
Do not merge or substitute these with duplicate gaming/yoga cases. The briefs avoid later
reassertions by using late sessions for permanent changes and narrower, explicit scopes.
Use casual speech and contractions. Avoid explanations of memory policies in dialogue or QA.
For scoped post-expiry QA, ask the original habitual choice itself, not merely whether the
end date has passed. Answer with the resumed choice, not meta language about scope. Use
expected_action=REVERT for post_scope_reversion. First drift QA must actually retain the old
baseline; last must replace it. For noise, one frustrated/joking contradiction is enough;
do not add a final explanatory 'just kidding' turn that directly gives the gold fact.
Keep exchanges to TWO turns unless a third is essential; stage1 thought, stage2 trial,
stage3 established shift should sound like separate conversations, not repeated templates.
Do not copy formal phrasing from the briefs. Choose natural anchors inside each specified
session BEFORE its farewell, where original adjacent turns still make sense.
'''

def run(s):
 sid=s['sample_id']
 c=context(s)
 for row in c['sessions']:
  row.pop('observations',None);row.pop('event_summary',None)
 r=ask(sid+'-A-planned',PROMPT_A.split('INPUT:')[0]+'\n'+GUIDANCE+'\nINPUT:\n'+json.dumps({'briefs':PLANS[sid],'reserved_native':json.loads((WORK/(sid+'-native.json')).read_text()),'original':c},ensure_ascii=False),20000,'low')
 save(WORK/(sid+'-A-planned.json'),r)
 if len(r.get('cases',[]))!=8:raise ValueError(sid+' did not generate eight cases')
 save(WORK/(sid+'-A.json'),r)

if __name__=='__main__':
 save(WORK/'design_briefs.json',PLANS)
 with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,json.loads((ROOT/'locomo3_source.json').read_text())))
