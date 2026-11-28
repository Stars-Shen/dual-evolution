"""Frozen Mini-Dev inputs, cutoff ledger and diagnostic artifacts."""
import copy
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/home/wqshen/memory-evolution')
DATASET = Path(os.environ.get('MINIDEV_DATASET', ROOT/'locomo3_minidev.json')).resolve()
OUT = Path(os.environ.get('MINIDEV_OUTPUT', ROOT/'results/minidev-qwen3-v1')).resolve()
NAMESPACE = os.environ.get('MINIDEV_NAMESPACE', 'minidev_qwen3_v2')
if DATASET != ROOT/'locomo3_minidev.json' and (
    OUT == ROOT/'results/minidev-qwen3-v1' or NAMESPACE == 'minidev_qwen3_v2'
):
    raise ValueError('Set fresh MINIDEV_OUTPUT and MINIDEV_NAMESPACE for a revised dataset')

def read(path):
    return json.loads(Path(path).read_text())

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    temp.replace(path)

def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')

def sessions(conv):
    return sorted((k for k in conv if re.fullmatch(r'session_\d+', k)), key=lambda k:int(k.split('_')[1]))

def prepare():
    original = read(DATASET)
    runtime, evaluation, mappings = [], [], {}
    for sample in original:
        cid = sample['sample_id']
        conv = copy.deepcopy(sample['conversation'])
        mapping = {}
        for session in sessions(conv):
            number = int(session.split('_')[1])
            for i, turn in enumerate(conv[session], 1):
                old = turn['dia_id']
                turn['dia_id'] = f'D{number}:{i}'
                mapping[old] = turn['dia_id']
        mappings[cid] = {'original_to_runtime':mapping, 'runtime_to_original':{v:k for k,v in mapping.items()}}
        runtime.append({'sample_id':cid, 'conversation':conv})
        for evo in sample['evolution_qa']:
            for i, qa in enumerate(evo['qa_pairs']):
                row = dict(qa, qid=f"{evo['evo_id']}.{i}", sample_id=cid,
                           evo_id=evo['evo_id'], evo_type=evo['evo_type'],
                           baseline_fact=evo['baseline_fact'], source=evo.get('source','synthetic'),
                           baseline_evidence=[mapping[x] for x in evo['baseline_evidence']],
                           trigger_evidence=[mapping[x] for x in evo['trigger_evidence']])
                assert row['query_after_session'] in sessions(conv)
                evaluation.append(row)
    assert len(evaluation)==48 and '_inj_' not in json.dumps(runtime)
    for name, obj in [('runtime_conversations.json',runtime),('evaluation.json',evaluation),('dia_id_mapping.json',mappings)]:
        path=OUT/name
        if path.exists(): assert read(path)==obj, f'Frozen input differs: {path}'
        else: save(path,obj)
    policy = {
        'dataset_sha256':hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        'model':'Qwen3-8B','temperature':0,'enable_thinking':False,
        'model_manifest':read(BASE/'configs/qwen3-model.json'),
        'embedding':'local/Qwen3-Embedding-0.6B; CPU; normalized; no query prefix',
        'prompt_policy':'Unmodified author LoCoMo writer and reader templates; gold/annotations excluded',
        'cutoff_policy':'Await all session writes and cutoff QA before exposing next session; isolated stores',
        'nemori_session_boundary':'Native add_messages batch_size=1, flush and drain at EVERY session end',
        'nemori_reader':{'episodes':10,'semantic':20,'original_episodes':2,'method':'vector','order':'native'},
        'timem_session_boundary':'Original daily calendar/backfill retained; hook before advancing calendar',
        'timem_input_fix':'Retain odd trailing turn as singleton; never pad invented dialogue',
        'transport_timeout_seconds':1800,
        'metrics':{
            'judge':'openai/gpt-6-luna via OpenRouter; binary semantic correctness; method-blind',
            'Plasticity':['current_state','after_stage_3','in_scope','implicit_consequence'],
            'Stability':['after_stage_1','baseline_preserved','post_scope_reversion'],
            'Historical Fidelity':['historical_state'],
            'SP-F1':'2 * Stability * Plasticity / (Stability + Plasticity); zero if both zero',
            'aggregation':'QA micro mean, report numerator/denominator; 5 evo types also separately',
            'paired_success':'Both QA correct in each 2-QA case; singles reported separately'
        },
        'expected':{'cases':30,'qa_per_method':48,'sessions_per_method':93},
        'interpretation':'Do not change dataset or force expected failure patterns after observing scores'
    }
    if DATASET != ROOT/'locomo3_minidev.json':
        policy['timem_refiner_compatibility'] = 'Shipped LoCoMo templates and labelled-ID parsing'
    path=OUT/'protocol.json'
    if path.exists(): assert read(path)==policy
    else: save(path,policy)
    return runtime,evaluation

def delta(before, after):
    result={}
    for table in sorted(set(before)|set(after)):
        a={str(r['id']):r for r in before.get(table,[])}
        b={str(r['id']):r for r in after.get(table,[])}
        result[table]={'added':[b[k] for k in b.keys()-a.keys()],
                       'deleted':[a[k] for k in a.keys()-b.keys()],
                       'updated':[{'before':a[k],'after':b[k]} for k in a.keys()&b.keys() if a[k]!=b[k]]}
    return result

class CutoffLedger:
    def __init__(self, conv):
        self.order=sessions(conv); self.completed=[]; self.current=None
    def begin(self, session):
        assert self.current is None and session==self.order[len(self.completed)]
        self.current=session
    def commit(self, session):
        assert self.current==session
        self.completed.append(session); self.current=None
    def assert_query(self, qa):
        assert self.current is None and self.completed[-1]==qa['query_after_session']
        return {'completed_sessions':list(self.completed),'future_sessions_ingested':False}

if __name__=='__main__':
    data,qa=prepare()
    # A future cutoff must fail before its session is committed.
    ledger=CutoffLedger(data[0]['conversation'])
    ledger.begin('session_1');ledger.commit('session_1')
    try: ledger.assert_query({'query_after_session':'session_2'})
    except AssertionError: pass
    else: raise AssertionError('Future-cutoff guard failed')
    print(json.dumps({'input_preflight':'passed','conversations':len(data),'questions':len(qa)}))
