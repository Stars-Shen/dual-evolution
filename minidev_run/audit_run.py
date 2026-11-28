"""Read-only artifact integrity and prefix-isolation checks."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from common import DATASET,ROOT,BASE,OUT,read,save,sessions,digest

def code_manifest():
    paths=list((ROOT/'minidev_run').glob('*.py'))
    paths+=list((BASE/'external/nemori/nemori').rglob('*.py'))
    paths+=list((BASE/'external/nemori/evaluation/locomo').glob('*.py'))
    paths+=list((BASE/'external/TiMem/timem').rglob('*.py'))
    paths+=list((BASE/'external/TiMem/experiments/datasets/locomo').glob('*.py'))
    paths+=list((BASE/'external/TiMem/config/datasets/locomo').glob('*.yaml'))
    paths+=[BASE/'src'/x for x in ('timem_bootstrap.py','timem_native_transport.py','nemori_native_adapter.py',
                                'local_transfer_nemori.py','local_transfer_timem_gateway.py')]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def main():
    original=read(DATASET)
    runtime=read(OUT/'runtime_conversations.json')
    mapping=read(OUT/'dia_id_mapping.json')
    questions=read(OUT/'evaluation.json')
    assert len(questions)==48
    total_turns=0
    for source,clean in zip(original,runtime):
        assert set(clean)=={'sample_id','conversation'}
        cid=clean['sample_id'];assert cid==source['sample_id']
        for session in sessions(clean['conversation']):
            raw=source['conversation'][session];safe=clean['conversation'][session]
            total_turns+=len(raw)
            assert len(raw)==len(safe)
            for i,(a,b) in enumerate(zip(raw,safe),1):
                assert b['dia_id']==f"D{session.split('_')[1]}:{i}"
                assert {k:v for k,v in a.items() if k!='dia_id'}=={k:v for k,v in b.items() if k!='dia_id'}
                assert mapping[cid]['runtime_to_original'][b['dia_id']]==a['dia_id']
    assert '_inj_' not in json.dumps(runtime)
    results={'runtime_input':{'valid':True,'conversations':3,'turns':total_turns,'questions':48},'methods':{}}
    by_id={s['sample_id']:s for s in runtime}
    for method in ('timem','nemori'):
        root=OUT/method
        answered=0;problems=[];operational=[]
        for qa in questions:
            path=root/'answers'/(qa['qid']+'.json')
            if not path.exists():continue
            row=read(path);answered+=1
            assert row['question']==qa['question']
            cutoff=int(qa['query_after_session'].split('_')[1])
            assert row['cutoff']['completed_sessions']==[f'session_{i}' for i in range(1,cutoff+1)]
            assert row['cutoff']['future_sessions_ingested'] is False
            snapshot=read(row['snapshot'])
            assert row['retrieved_context'] is not None
            calls=row['scope'].get('calls',row['scope'].get('transport_calls',[]))
            assert calls,'Missing actual generation provenance'
            for key in calls:
                record=read(root/'calls'/(key+'.json'))
                assert record['response']['model']=='Qwen3-8B'
                request=record['request']
                assert request['temperature']==0
                opts=request.get('chat_template_kwargs',request.get('extra_body',{}).get('chat_template_kwargs'))
                assert opts=={'enable_thinking':False}
                assert '_inj_' not in json.dumps(request)
            if method=='timem':
                for row2 in snapshot['l1_fragment_memories']:
                    sid=row2['session_id'].rsplit('_',1)[-1]
                    assert int(sid)<=cutoff,'Future source in TiMem snapshot'
                if not row['native_result'].get('execution',{}).get('success'):
                    operational.append({'qid':qa['qid'],'execution':row['native_result'].get('execution')})
            else:
                assert not snapshot['message_buffer']
                for table in ('episodes','semantic_memories'):
                    for entry in snapshot[table]:
                        assert entry['user_id']==f"{by_id[qa['sample_id']]['conversation']['speaker_a']}_{list(by_id).index(qa['sample_id'])}"
        status=read(root/'status.json') if (root/'status.json').exists() else {}
        results['methods'][method]={'answered':answered,'complete':answered==48 and status.get('stage')=='complete',
                                   'cutoff_audits_passed':answered,'operational_failures':operational}
    results['complete']=all(x['complete'] for x in results['methods'].values())
    save(OUT/'integrity_audit.json',results)
    save(OUT/'source_manifest.json',code_manifest())
    print(json.dumps(results,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
