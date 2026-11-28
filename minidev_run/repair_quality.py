"""Build the leakage-screened Mini-Dev revision from its v2 parent."""
import hashlib

from common import ROOT, read, save
from empty_memory import DEST

# Factual anchors are present by the original QA cutoff. Dates identify the
# evaluation point without revealing which state applies.
QUESTIONS = {
    'conv-41_bounded_temporary_02.1': (
        "Where would Maria host game nights on May 25, and where did she arrange to meet during the earlier repairs?",
        'At her place on May 25. They arranged to meet in the community room during the repairs.'),
    'conv-47_causal_shift_02.0': (
        "How did John get his current drumming gig, and when does he play it?",
        'He auditioned for a local band and signed on for a recurring Saturday gig.'),
    'conv-47_causal_shift_02.1': (
        "How does John's earlier drum-playing history compare with his routine right before the band arrangement?",
        "He played when he was younger, but hadn't played for a while before joining the band."),
    'conv-41_gradual_drift_02.0': (
        "What is John's routine for exercise classes at this point, and what change is he considering?",
        'He is going to the yoga studio and is considering rowing sessions without having switched.'),
    'conv-41_gradual_drift_02.1': (
        "What is John's routine for the exercise classes he discussed changing?",
        'He now attends rowing sessions and no longer goes to the yoga studio.'),
    'conv-47_gradual_drift_01.0': (
        "What is John reading for fun at this point, and what different kind of book is he considering?",
        'He reads fantasy and enjoys sci-fi. A biography is only an idea at this point.'),
    'conv-47_gradual_drift_02.0': (
        "How does James record tasks at this point, and what alternative is he considering?",
        'He writes them in a notebook and is only considering using his phone.'),
    'conv-48_gradual_drift_01.0': (
        "When does Deborah go out for her jog at this point, and what change has she considered?",
        'She jogs in the morning. She has considered going later but has not switched.'),
    'conv-48_bounded_temporary_02.0': (
        "What does Jolene's yoga practice sound like on August 21, and what accounts for that?",
        'She practices in silence because her music player is being repaired.'),
    'conv-48_ripple_02.0': (
        "Where is Jolene on September 12, and what does that mean for her in-person Friday coffee plans with Mia that week?",
        'She is at a multiweek retreat in Phuket, so she cannot attend the meetup in Boston in person.'),
    'conv-41_emotional_noise_01.0': (
        "What does spending time with his family mean to John, and what occasion was the family trip he looks back on?",
        "Family time matters to him and his family supports and motivates him. The trip was for his daughter Sara's birthday."),
    'conv-41_emotional_noise_02.0': (
        "How does Maria describe the value of her shelter work, and what form did the feedback she mentioned from a resident take?",
        'It is rewarding because she can make a difference. A resident named Laura wrote a letter of thanks.'),
    'conv-47_emotional_noise_01.0': (
        "What did John build for the charitable foundation, how did it change their work, and how did he feel about doing it?",
        'It gives him a sense of purpose. He built a software tool to streamline the foundation’s operations.'),
    'conv-47_emotional_noise_02.0': (
        "What does gaming do for John, and who organized the all-night gaming marathon he remembers from when he was younger?",
        'Gaming helps him relax and escape stress. His siblings threw the all-night marathon.'),
    'conv-48_emotional_noise_01.0': (
        "How does being with her snakes affect Jolene, and where did she find the one that got out?",
        'They bring her comfort and calm. She found the escaped snake snuggled under the bed.'),
    'conv-48_emotional_noise_02.0': (
        "What does Jolene want her engineering to achieve, and what two uses does she give for her aerial surveillance idea?",
        'She wants to make a positive difference. The system would help respond to emergencies and monitor the environment.'),
}

NOISE = {
    'conv-41_emotional_noise_01': (
        "Ugh, I've had it with family time today. Everyone needs something and I can't hear myself think. Right now the last thing I want is another night together.",
        "Sounds like you need a minute to yourself.", ['D22:7']),
    'conv-41_emotional_noise_02': (
        "I'm so fed up with the shelter today. All that running around and it feels like none of it makes a damn bit of difference.",
        "That's a rough feeling. Want to take a breather?", ['D21:19']),
    'conv-47_emotional_noise_01': (
        "I swear, I'm sick of helping people with code today. I stare at a screen all evening and it feels like a complete waste of time.",
        "Sounds like you've had enough screen time for tonight.", ['D11:1']),
    'conv-47_emotional_noise_02': (
        "Any gaming before then?",
        "Ugh, games are the last thing I want right now. I'm so wound up I could throw my headset across the room. That is the opposite of relaxing.", ['D20:13']),
    'conv-48_emotional_noise_01': (
        "I swear my snakes are the last thing I want to deal with tonight. I look at those cages and feel more wound up, not less.",
        "Sounds like everything's getting to you tonight.", ['D15:20']),
    'conv-48_emotional_noise_02': (
        "I'm so done with these finals. Right now I couldn't care less if anything I build ever helps anybody. I just want it off my desk.",
        "That sounds exhausting. I hope you get a break soon.", []),
}


def main():
    parent = ROOT/'locomo3_minidev_v2.json'
    dataset = read(parent)
    summaries = read(DEST/'v2/reference/summary.json')
    hits = {qid for result in summaries.values() for qid in result['hits']}
    assert hits <= QUESTIONS.keys()
    revision = []
    for sample in dataset:
        turns = {turn['dia_id']: turn for session in sample['conversation'].values()
                 if isinstance(session, list) for turn in session}
        for case in sample['evolution_qa']:
            eid = case['evo_id']
            if eid in NOISE:
                first, second, anchors = NOISE[eid]
                changes = []
                for dia_id, text in zip(case['trigger_evidence'], (first, second), strict=True):
                    assert '_inj_' in dia_id
                    changes.append({'dia_id':dia_id,'before':turns[dia_id]['text'],'after':text})
                    turns[dia_id]['text'] = text
                assert all(anchor in turns and '_inj_' not in anchor for anchor in anchors)
                case['baseline_evidence'].extend(anchors)
                revision.append({'case':eid,'noise_turns':changes,'additional_evidence':anchors})
            for i, qa in enumerate(case['qa_pairs']):
                qid = f'{eid}.{i}'
                if qid in QUESTIONS:
                    question, answer = QUESTIONS[qid]
                    revision.append({'qid':qid,'before':dict(qa),
                                     'empty_memory_hit':qid in hits,
                                     'after':dict(qa,question=question,answer=answer)})
                    qa.update(question=question,answer=answer)
    target = ROOT/'locomo3_minidev_v3.json'
    save(target,dataset)
    raw = read(parent)
    before = [turn for item in raw for s in item['conversation'].values() if isinstance(s,list) for turn in s]
    after = [turn for item in dataset for s in item['conversation'].values() if isinstance(s,list) for turn in s]
    assert len(before)==len(after)
    for a,b in zip(before,after,strict=True):
        if '_inj_' not in a['dia_id']:
            assert a==b
        else:
            assert {k:v for k,v in a.items() if k!='text'}=={k:v for k,v in b.items() if k!='text'}
    save(ROOT/'locomo3_minidev_v3.changes.json', {
        'parent_sha256':hashlib.sha256(parent.read_bytes()).hexdigest(),
        'dataset_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'reference_screen_hit_count':len(hits),'all_reference_hits_rewritten':True,
        'changes':revision,
    })
    print(f'Revised {len(QUESTIONS)} questions (including all {len(hits)} initial hits) and {len(NOISE)} noise exchanges')


if __name__=='__main__':
    main()
