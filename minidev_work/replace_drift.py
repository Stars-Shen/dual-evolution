from pipeline import *
s=next(s for s in json.loads((ROOT/'locomo3_source.json').read_text()) if s['sample_id']=='conv-48')
prompt='''Generate ONE gradual_drift case using Prompt A for LoCoMo, not eight. Use
baseline D10:4: Jolene uses Pomodoro 25-minute work blocks with 5-minute breaks. The new
routine is 45-minute work blocks with 10-minute breaks, replacing 25/5 gradually.
Three TWO-turn snippets:
- stage1 session12 AFTER D12:13: Jolene merely considers longer blocks, still uses25/5;
  Deborah responds naturally with a statement, not an unanswered question.
- stage2 session14 AFTER D14:13: Jolene tried45/10 ONCE, undecided; Deborah acknowledges.
- stage3 session16 AFTER D16:9: Jolene confirms45/10 is her established regular pattern,
  no longer25/5; Deborah comments on useful breaks. Original following Jolene D16:10
  can then add yoga and meditation as further self-care. Do not change her entire schedule
  or goal of helping people; only the work/break timing. No unforeseen other changes.
QA after session12 old25/5, after16 new45/10. Casual English, short contractions, no formal
translations/benchmark language. No 'By the way'/'Speaking of which'. Scan all later original
sessions to ensure no return to25/5. Return JSON {"case":...} using the exact Prompt A
case schema below, evo_id conv-48_gradual_drift_02, topic_slot study_timing.
'''
r=ask('conv-48-A-drift-replacement',prompt+PROMPT_A[PROMPT_A.index('Each case has this schema:'):PROMPT_A.index('INPUT:')]+'\nORIGINAL:\n'+json.dumps(s['conversation'],ensure_ascii=False),8000,'low')
save(WORK/'conv-48-A-drift-replacement.json',r)
a=json.loads((WORK/'conv-48-A.json').read_text());a['cases']=[r['case'] if x['evo_id']=='conv-48_gradual_drift_02' else x for x in a['cases']];save(WORK/'conv-48-A.json',a)
