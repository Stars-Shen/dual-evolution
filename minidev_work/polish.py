from pipeline import *

def replace_anchor(case, old, new):
 for t in case['injected_turns']:
  if t['after_dia_id']==old:t['after_dia_id']=new

for sid in ['conv-41','conv-47','conv-48']:
 a=json.loads((WORK/(sid+'-A.json')).read_text()); by={x['topic_slot']:x for x in a['cases']}
 for x in a['cases']:
  # Normalize typographic punctuation without changing source dialogue.
  for t in x['injected_turns']:
   t['text']=t['text'].replace('’',"'").replace('‘',"'")
 if sid=='conv-41':
  x=by['shelter_volunteering'];x['injected_turns'][0]['text']="Helping out at the shelter, what a terrible use of an evening. I should've stayed home and yelled at the TV instead."
  x['injected_turns'][1]['text']="Ha, that's one way to review your evening."
  x=by['family_support'];x['injected_turns'][0]['text']="Family time? Ugh, the worst. Next time I'm inviting a houseplant instead."
  x['injected_turns'][1]['text']="Ha, good luck getting it to play board games."
  x=by['music_for_relaxation'];x['injected_turns'][0]['text']="I've got an ear infection. The doctor said no music from July 7 through July 18, so I'm just sitting quietly when I need to unwind."
  x['qa_pairs'][1]['question']='What does Maria turn to for a peaceful moment now that the quiet period is over?'
  by['hosting_friends']['qa_pairs'][1]['question']='Where can Maria host game nights now that the floor repairs are over?'
  x=by['expressive_writing'];x['injected_turns'][1]['text']="Could be nice to hear your thoughts back."
  x['injected_turns'][3]['text']="Sounds like it was worth trying."
  x=by['exercise_classes'];x['injected_turns'][1]['text']="That could be a fun change of pace."
  x['injected_turns'][3]['text']="Nice, sounds like it was worth a go."
  replace_anchor(x,'D26:12','D26:16')
  replace_anchor(x,'D30:20','D30:22')
  replace_anchor(by['faith_community'],'D30:20','D30:22')
  replace_anchor(by['hosting_friends'],'D14:20','D14:23')
 elif sid=='conv-47':
  replace_anchor(by['diet'],'D24:3','D24:21')
  x=by['leisure_reading'];x['injected_turns'][1]['text']="Could be a nice change of pace."
  x['injected_turns'][3]['text']="Nice, sometimes trying something different pays off."
  replace_anchor(x,'D19:5','D19:17')
  by['skateboarding']['qa_pairs'][1]['question']='What outdoor activity can James get back to now that the repair period is over?'
  by['skateboarding']['qa_pairs'][1]['answer']='Going for a skateboard ride.'
  by['beach_metal_detecting']['qa_pairs'][1]['question']='What beach hobby can John get back to now that the wildlife survey is over?'
  by['beach_metal_detecting']['qa_pairs'][1]['answer']='Searching the beach with his metal detector.'
  replace_anchor(by['task_organization'],'D25:19','D25:25')
  replace_anchor(by['task_organization'],'D29:7','D29:13')
 else:
  by['household_scents']['baseline_evidence']=['D11:5','D28:16','D28:18']
  x=by['running_schedule'];x['injected_turns'][1]['text']="Could be worth trying when you feel like a change."
  x['injected_turns'][3]['text']="Nice, a chance to see what suits you."
  by['learning_goal']['injected_turns'][4]['text']="I've dropped the surfing lessons. I've stuck with watercolor class every week instead, and I'm really enjoying it."
  by['sentimental_keepsake']['qa_pairs'][1]['question']="Now that the clasp repair period is over, what does Deborah take to the waterside spot by her mother's old house?"
  by['sentimental_keepsake']['qa_pairs'][1]['answer']='The amulet that reminds her of her mother.'
  by['practice_music']['qa_pairs'][1]['question']='What does Jolene listen to during yoga now that the music-player repair period is over?'
 save(WORK/(sid+'-A.json'),a)
 native=json.loads((WORK/(sid+'-B-relaxed.json')).read_text())['candidates']
 if sid in ['conv-41','conv-48']:
  native=native[:1]
  anchor=json.loads((WORK/(sid+'-B-anchored.json')).read_text())['case']
  if sid=='conv-41':
   anchor['baseline_fact']='John takes Max to the creek most mornings before breakfast.'
   anchor['qa_pairs'][0]['question']="How does the news John shared affect his usual breakfast-time creek outing?"
   anchor['qa_pairs'][0]['answer']="Max can no longer go with him because Max has died. No replacement companion is mentioned."
  else:
   anchor['baseline_injected_turns'][0]['text']="Friday mornings are coffee with Mia. We always meet at the little cafe down the street from my place in Boston."
   anchor['baseline_injected_turns'][1]['text']="Nice, a bit of time that isn't just work."
  native.append(anchor)
 if sid=='conv-47':native[0]['qa_pairs'][0]['question']='How many dogs does James have now?'
 if sid=='conv-48':
  native[0]['topic_slot']='gaming_availability'
  native[0]['qa_pairs'][0]['question']='How easy is it for Jolene to make time for gaming with her partner now?'
 save(WORK/(sid+'-native.json'),native)
