from pipeline import *

def exchange(x,stage,anchor,lines):
 old=[t for t in x['injected_turns'] if t['stage']==stage]
 session=old[0]['session']
 fresh=[{'session':session,'after_dia_id':anchor,'stage':stage,'speaker':speaker,'text':text} for speaker,text in lines]
 x['injected_turns']=[t for t in x['injected_turns'] if t['stage']!=stage]+fresh
 x['injected_turns'].sort(key=lambda t:t['stage'])

for sid in ['conv-41','conv-47','conv-48']:
 a=json.loads((WORK/(sid+'-A.json')).read_text());by={x['topic_slot']:x for x in a['cases']}
 if sid=='conv-41':
  for t in by['shelter_volunteering']['injected_turns']:t['after_dia_id']='D23:9'
  x=by['music_for_relaxation'];x['injected_turns'][0]['text']="I'm in. I've got an ear infection, though. The doctor said no music from July 7 through July 18, so I'm just sitting quietly when I need to unwind."
  x['injected_turns'][1]['text']="Ouch, hope it clears up soon. We'll catch you at the next meeting."
 elif sid=='conv-47':
  exchange(by['music_performance'],1,'D26:6',[
   ('John',"I got some other good news too. I auditioned for a local band and signed on for an ongoing Saturday gig. I'm back playing drums regularly!"),
   ('James',"That's brilliant! Nice to hear you're playing again.")])
  x=by['leisure_reading']
  for t in x['injected_turns']:
   if t['stage']==1:t['after_dia_id']='D17:12'
  exchange(x,2,'D19:17',[
   ('James',"Still finding time for books with all that gaming?"),
   ('John',"Yeah, I tried a biography this week. Just the one so far, but it was better than I expected.")])
  exchange(x,3,'D21:10',[
   ('James',"Read anything good lately?"),
   ('John',"I've been reaching for biographies whenever I read for fun now. They've taken the place of fantasy and sci-fi for me.")])
  exchange(by['task_organization'],2,'D27:6',[
   ('John',"Are you keeping all those new ideas and things to do in your notebook?"),
   ('James',"Mostly, yeah. I tried recording one to-do list on my phone this week. Handy when I didn't have the notebook with me.")])
  exchange(by['volunteering'],1,'D27:14',[
   ('John',"Helping people with my coding, what a terrible way to spend an evening. Clearly I should just talk to my wall instead."),
   ('James',"Ha, I'm sure the wall would be thrilled.")])
  exchange(by['gaming_stress_relief'],1,'D23:6',[
   ('James',"Any relaxing gaming nights before then?"),
   ('John',"Games? About as relaxing as a fire alarm. What a lovely way to unwind!")])
  for t in by['beach_metal_detecting']['injected_turns']:t['after_dia_id']='D7:20'
 else:
  exchange(by['diet'],1,'D30:10',[
   ('Deborah',"Have you made any of that lasagna you like lately?"),
   ('Jolene',"No, I had tests after a reaction and found out I'm allergic to wheat. I've given up my usual lasagna for good. Rice bowls are my comfort food now.")])
  exchange(by['household_scents'],1,'D30:17',[
   ('Jolene',"Our building just banned scented oils after a neighbor had a serious breathing emergency. I've stopped using lavender and rosemary oils at home. I'm keeping the room unscented from now on."),
   ('Deborah',"That sounds scary. Keeping the oils out makes sense.")])
  x=by['running_schedule']
  exchange(x,1,'D17:15',[
   ('Jolene',"Still getting out for those morning runs?"),
   ('Deborah',"Yeah. I've wondered about going later, but I'm still going out in the morning.")])
  exchange(x,2,'D19:15',[
   ('Jolene',"Still running in the mornings too?"),
   ('Deborah',"Usually, yeah. I tried one afternoon jog yesterday to see how it felt.")])
  exchange(x,3,'D21:17',[
   ('Jolene',"How are those afternoon runs working out?"),
   ('Deborah',"Really well. My main jog is in the late afternoon now, instead of the morning. I've settled into it.")])
  exchange(by['practice_music'],1,'D19:24',[
   ('Deborah',"And how's your yoga practice going this week?"),
   ('Jolene',"My music player's in for repairs from August 19 through August 22, so I'm doing yoga in silence until I get it back.")])
 save(WORK/(sid+'-A.json'),a)
 n=json.loads((WORK/(sid+'-native.json')).read_text())
 if sid=='conv-41':
  n[1]['baseline_injected_turns'][0]['text']="Most mornings before breakfast, I take Max, our dog, down to the creek. It's our little routine."
 save(WORK/(sid+'-native.json'),n)
