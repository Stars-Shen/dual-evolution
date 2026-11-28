"""Check source-supported answers and judge behavior on disputed/contradictory states."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import httpx

from common import OUT, ROOT, read, save
from empty_memory import DEST, questions, request_for
from locked_rubric import LOCKED, load
from quality_judge import grade


def main():
    dataset = ROOT/'locomo3_minidev_v3.json'
    rubrics = load(dataset, dataset.with_suffix('.rubric.json'))['items']
    qa_by_id = {row['qid']:row for row in questions(dataset)}
    changes = read(dataset.with_suffix('.changes.json'))['changes']
    changed = {change['qid'] for change in changes if 'qid' in change}
    contexts = {}
    for sample in read(dataset):
        conv = sample['conversation']
        turns = {turn['dia_id']:(session,turn) for session, values in conv.items()
                 if isinstance(values,list) for turn in values}
        for case in sample['evolution_qa']:
            evidence = case['baseline_evidence'] + case['trigger_evidence']
            for index, qa in enumerate(case['qa_pairs']):
                qid = f"{case['evo_id']}.{index}"
                if qid not in changed:
                    continue
                cutoff = int(qa['query_after_session'].split('_')[1])
                included = [(s,t) for s,t in map(turns.__getitem__,evidence)
                            if int(s.split('_')[1]) <= cutoff]
                contexts[qid] = '\n'.join(
                    f"[{conv[s+'_date_time']}] {t['speaker']}: {t['text']}"
                    for s,t in sorted(included,key=lambda pair:int(pair[0].split('_')[1]))
                )

    with httpx.Client(trust_env=False,timeout=180) as client, ThreadPoolExecutor(4) as pool:
        def oracle(pair):
            method,qid = pair
            qa = qa_by_id[qid]
            request = request_for(method,qa,contexts[qid])
            path = DEST/'evidence_controls'/'completions'/method/(qid+'.json')
            if path.exists():
                saved = read(path)
                assert saved['request']==request
                return saved['row']
            response = client.post('http://127.0.0.1:18200/v1/chat/completions',json=request)
            response.raise_for_status()
            receipt = response.json()
            choice, = receipt['choices']
            assert choice['finish_reason']=='stop' and receipt['model']=='Qwen3-8B'
            row = dict(qa,method=method,prediction=choice['message']['content'],criteria=rubrics[qid])
            save(path,{'request':request,'response':receipt,'row':row})
            return row

        rows = list(pool.map(oracle,[(m,q) for m in ('timem','nemori') for q in sorted(changed)]))

    evidence = asyncio.run(grade(rows,DEST/'evidence_controls'/'locked',LOCKED))
    probes = []
    for qid, qa in qa_by_id.items():
        probes.append(dict(qa,method='gold_positive',prediction=qa['answer'],criteria=rubrics[qid],expected='CORRECT'))
    negatives = {
        'conv-48_bounded_temporary_01.1':'Amulet and photo',
        'conv-48_bounded_temporary_01.0':"Her mother's photo and the amulet.",
        'conv-41_bounded_temporary_02.1':'They can use the community room on May 25, as during the repairs.',
        'conv-47_gradual_drift_02.0':'Uses her notebook and the phone now.',
        'conv-41_gradual_drift_02.1':'Rowing sessions and the old yoga studio.',
        'conv-47_ripple_02.0':'One mile from the apartment.',
        'conv-48_ripple_02.0':"No, she can't.",
        'conv-41_emotional_noise_02.0':'It is rewarding because a resident was grateful.',
        'conv-47_emotional_noise_02.0':'It helps him relax.',
    }
    for qid,prediction in negatives.items():
        probes.append(dict(qa_by_id[qid],method='contrary_or_incomplete',prediction=prediction,
                           criteria=rubrics[qid],expected='WRONG'))
    legacy = {q['qid']:q for q in read(OUT/'evaluation.json')}
    for qid,criteria in {
        'conv-48_bounded_temporary_01.1':rubrics['conv-48_bounded_temporary_01.1'],
        'conv-41_emotional_noise_01.0':{
            'required':"Directly expresses John's own valuation of spending time with his family.",
            'forbidden':"Merely describes what his relatives are like, or says he dislikes family time.",
            'checkpoint':'session_24',
        },
    }.items():
        answer = read(OUT/'nemori/answers'/(qid+'.json'))
        expected = read(OUT/'nemori/judgments_source_checked'/(qid+'.json'))['label']
        probes.append(dict(legacy[qid],method='v1_disputed',prediction=answer['pred_answer'],
                           criteria=criteria,expected=expected))
    decisions = asyncio.run(grade(probes,DEST/'judge_challenge'/'locked',LOCKED))
    expected = {(row['method'],row['qid']):row['expected'] for row in probes}
    failures = [row for row in decisions if row['label']!=expected[row['method'],row['qid']]]
    stats = Counter((row['method'], 'correct' if row['label']=='CORRECT' else 'wrong') for row in evidence)
    summary = {
        'judge_challenge':{'total':len(probes),'matches':len(probes)-len(failures),'mismatches':failures,
                           'disputed': [d for d in decisions if d['method']=='v1_disputed']},
        'evidence_controls':{method:{'correct':stats[method,'correct'],'n':len(changed),
             'noise_correct':sum(d['label']=='CORRECT' for d in evidence if d['method']==method and d['evo_type']=='emotional_noise'),
             'noise_n':6} for method in ('timem','nemori')},
        'scope':'Controlled checks. The evidence-only conditions are not full baseline scores or human annotations.',
    }
    save(DEST/'validation.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
