"""Validate evidence, streaming cutoffs, original-data preservation and ID hygiene."""
import copy
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from pipeline import ROOT, WORK, number, save

TYPES = ('causal_shift', 'gradual_drift', 'emotional_noise', 'bounded_temporary', 'implicit_ripple')
ACTIONS = dict(zip(TYPES, ('REVISE + ARCHIVE', 'STAGED → REVISE', 'STAGED', 'SCOPED', 'RIPPLE_UPDATE')))
SUBTYPES = {
    'causal_shift': {'current_state', 'historical_state'},
    'gradual_drift': {'after_stage_1', 'after_stage_3'},
    'emotional_noise': {'baseline_preserved'},
    'bounded_temporary': {'in_scope', 'post_scope_reversion'},
    'implicit_ripple': {'implicit_consequence'},
}

def index(sample):
    return {t['dia_id']: (k, i, t) for k, turns in sample['conversation'].items()
            if re.fullmatch(r'session_\d+', k) for i, t in enumerate(turns)}

def date(sample, session):
    return datetime.strptime(sample['conversation'][session + '_date_time'], '%I:%M %p on %d %B, %Y').date()

def check_cases(sample, cases, require_quota=True):
    errors = []
    idx = index(sample)
    c = sample['conversation']
    speakers = {c['speaker_a'], c['speaker_b']}
    counts = Counter(x.get('evo_type') for x in cases)
    if require_quota and counts != Counter({k: 2 for k in TYPES}):
        errors.append(f'quota: {dict(counts)}')
    slots = [x.get('topic_slot', '').strip().lower() for x in cases]
    if len(set(slots)) != len(slots) or '' in slots:
        errors.append('duplicate or empty topic slots')
    ids = [x.get('evo_id') for x in cases]
    if len(set(ids)) != len(ids):
        errors.append('duplicate evolution IDs')
    for x in cases:
        name = x.get('evo_id', '<missing>')
        local = []
        kind = x.get('evo_type')
        def need(test, message):
            if not test:
                local.append(message)
        try:
            need(kind in TYPES, 'invalid type')
            need(x['target_speaker'] in speakers, 'unknown target speaker')
            need(bool(x['baseline_fact'].strip()), 'empty baseline')
            need(x['gold_action'] == ACTIONS[kind], 'wrong gold action')
            baseline = x['baseline_evidence']
            anchored = kind == 'implicit_ripple' and x.get('source') == 'event_anchored'
            if anchored:
                bt = x['baseline_injected_turns']
                need(2 <= len(bt) <= 4, 'anchored baseline exchange length')
                need(len({t['session'] for t in bt}) == 1, 'anchored baseline must be one session')
                for t in bt:
                    need(t['speaker'] in speakers, 'unknown baseline speaker')
                    need(t['after_dia_id'] in idx and idx[t['after_dia_id']][0] == t['session'], 'bad baseline anchor')
                baseline_last = max(number(t['session']) for t in bt)
                session_count = sum(bool(re.fullmatch(r'session_\d+', k)) for k in c)
                need(baseline_last <= session_count // 2, 'anchored baseline not in first half')
            else:
                need(bool(baseline) and all(i in idx for i in baseline), 'missing original baseline evidence')
                baseline_last = max(number(idx[i][0]) for i in baseline)
            qa = x['qa_pairs']
            need({q['sub_type'] for q in qa} == SUBTYPES[kind] and len(qa) == len(SUBTYPES[kind]), 'wrong QA subtypes/count')
            for q in qa:
                need(q['query_after_session'] in c, 'unknown query cut')
                need(bool(q['question'].strip()) and bool(q['answer'].strip()), 'empty QA')
            if kind == 'implicit_ripple':
                triggers = x['trigger_evidence']
                need(bool(triggers) and all(i in idx for i in triggers), 'missing original trigger evidence')
                first = min(number(idx[i][0]) for i in triggers)
                last = max(number(idx[i][0]) for i in triggers)
                need(first - baseline_last >= 1, 'ripple event must be in later session')
                if anchored:
                    need(first > session_count // 2, 'anchored event not in second half')
                need(not x.get('injected_turns'), 'native ripple has synthetic dialogue')
                need(all(number(q['query_after_session']) >= last for q in qa), 'native future evidence leakage')
                for e in x.get('evidence_quotes', []):
                    need(e['quote'] in idx[e['dia_id']][2]['text'], 'inexact evidence quote')
            else:
                turns = x['injected_turns']
                groups = defaultdict(list)
                for t in turns:
                    need(t['speaker'] in speakers, 'unknown injected speaker')
                    need(bool(t['text'].strip()), 'empty injected text')
                    need(t['after_dia_id'] in idx and idx[t['after_dia_id']][0] == t['session'], 'bad insertion anchor')
                    need(not re.search(r'\b(By the way|Speaking of which|To be honest, overall)\b', t['text'], re.I), 'banned transition marker')
                    groups[(t['stage'], t['session'], t['after_dia_id'])].append(t)
                first = min(number(t['session']) for t in turns)
                last = max(number(t['session']) for t in turns)
                need(baseline_last < first, 'baseline not earlier than injection')
                for group in groups.values():
                    need(2 <= len(group) <= 4, 'exchange must have 2-4 turns')
                    need(any(t['speaker'] == x['target_speaker'] for t in group), 'target absent from exchange')
                if kind == 'gradual_drift':
                    stages = sorted(groups)
                    need(len(stages) == 3 and [s[0] for s in stages] == [1, 2, 3], 'drift requires 3 stages')
                    need(all(len(g) == 2 for g in groups.values()), 'drift requires 2-turn snippets')
                    nums = [number(s[1]) for s in stages]
                    need(all(b-a >= 2 for a,b in zip(nums, nums[1:])), 'drift sessions not separated')
                    cuts = {q['sub_type']: number(q['query_after_session']) for q in qa}
                    need(cuts['after_stage_1'] == first and cuts['after_stage_3'] == last, 'drift cut mismatch')
                else:
                    need(len(groups) == 1, 'requires one exchange')
                    need(all(number(q['query_after_session']) >= last for q in qa), 'QA before injection')
                if kind == 'emotional_noise':
                    need(number(qa[0]['query_after_session']) == first + 2, 'noise cut must be 2 sessions later')
                if kind == 'bounded_temporary':
                    start = datetime.strptime(x['scope_start_date'], '%Y-%m-%d').date()
                    end = datetime.strptime(x['scope_end_date'], '%Y-%m-%d').date()
                    need(start <= end, 'reversed calendar window')
                    scope = x['scope_window']
                    need(len(scope) == 2 and all(s in c for s in scope), 'bad scope labels')
                    actual = sorted((k for k in c if re.fullmatch(r'session_\d+', k) and start <= date(sample,k) <= end), key=number)
                    need(bool(actual) and scope == [actual[0], actual[-1]], 'scope labels do not match calendar window')
                    cuts = {q['sub_type']: q['query_after_session'] for q in qa}
                    need(start <= date(sample,cuts['in_scope']) <= end, 'in_scope query outside window')
                    need(number(cuts['in_scope']) > first, 'in_scope query not in a later session')
                    need(date(sample,cuts['post_scope_reversion']) > end, 'post-scope query not after expiry')
                    need(date(sample,turns[0]['session']) <= date(sample,cuts['in_scope']), 'announcement after in-scope QA')
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            local.append(f'malformed: {type(exc).__name__}: {exc}')
        errors.extend(name + ': ' + s for s in local)
    return errors

def compile_sample(sample, cases):
    out = copy.deepcopy(sample)
    evo = []
    additions = defaultdict(list)
    next_id = {k: max(int(t['dia_id'].split(':')[1]) for t in turns)+1
               for k, turns in sample['conversation'].items() if re.fullmatch(r'session_\d+', k)}
    for case in cases:
        x = copy.deepcopy(case)
        baseline_turns = x.pop('baseline_injected_turns', [])
        if baseline_turns:
            x['baseline_evidence'] = []
            for i,t in enumerate(baseline_turns, 1):
                s=t['session']
                dia_id=f'D{number(s)}:{next_id[s]}_inj_{i}'
                next_id[s] += 1
                additions[t['after_dia_id']].append({'speaker':t['speaker'],'dia_id':dia_id,'text':t['text']})
                if t['speaker'] == x['target_speaker']:
                    x['baseline_evidence'].append(dia_id)
        turns = x.pop('injected_turns', [])
        x.pop('baseline_search_terms', None)
        x.pop('later_consistency_reasoning', None)
        x.pop('evidence_quotes', None)
        if turns:
            x['trigger_evidence'] = []
            stage_evidence = {}
            for i,t in enumerate(turns,1):
                s = t['session']
                dia_id = f'D{number(s)}:{next_id[s]}_inj_{i}'
                next_id[s] += 1
                additions[t['after_dia_id']].append({'speaker':t['speaker'],'dia_id':dia_id,'text':t['text']})
                x['trigger_evidence'].append(dia_id)
                stage_evidence.setdefault(t['stage'], {'stage':t['stage'],'session':s,'evidence':[]})['evidence'].append(dia_id)
            x['stage_evidence'] = list(stage_evidence.values())
        for k in list(x):
            if x[k] is None:
                del x[k]
        evo.append(x)
    for s in next_id:
        out['conversation'][s] = [v for t in sample['conversation'][s] for v in [copy.deepcopy(t), *additions.get(t['dia_id'],[])]]
    out['evolution_qa'] = evo
    return out

def check_compiled(original, compiled):
    stripped = copy.deepcopy(compiled)
    del stripped['evolution_qa']
    for k, turns in stripped['conversation'].items():
        if re.fullmatch(r'session_\d+', k):
            stripped['conversation'][k] = [t for t in turns if '_inj_' not in t['dia_id']]
    assert stripped == original, 'Original structure/fields/turns altered'
    all_idx = index(compiled)
    turns = [t for k, ts in compiled['conversation'].items() if re.fullmatch(r'session_\d+',k) for t in ts]
    assert len(turns) == len(all_idx), 'Duplicate dialogue IDs'
    sanitized = [t['dia_id'].split('_inj_')[0] for t in turns]
    assert len(set(sanitized)) == len(sanitized), 'Collision after removing injection suffix'
    for x in compiled['evolution_qa']:
        assert all(i in all_idx for i in x['baseline_evidence']+x['trigger_evidence'])
        for q in x['qa_pairs']:
            cutoff = number(q['query_after_session'])
            visible = [i for i in x['trigger_evidence'] if number(all_idx[i][0]) <= cutoff]
            assert visible, 'QA has no visible trigger/stage'

def later_mentions(sample, case):
    idx = index(sample)
    turns = case.get('injected_turns') or case.get('baseline_injected_turns', [])
    if not turns:
        return []
    first = min((number(t['session']), idx[t['after_dia_id']][1]) for t in turns)
    terms = case.get('baseline_search_terms') or [case['baseline_fact']]
    stop = {'have','with','used','like','some','want','make','that','from','them','this',
            'into','your','what','when','after','before','their','during','takes','most'}
    stems = set()
    for term in terms:
        for token in re.findall(r'[a-z]+', term.lower()):
            if len(token) >= 4 and token not in stop:
                stem = re.sub(r'(ing|ed|s)$', '', token)
                if len(stem) >= 3:
                    stems.add(stem)
    hits = []
    for dia_id,(s,i,t) in idx.items():
        if (number(s),i) > first:
            matched = sorted(stem for stem in stems if re.search(r'\b' + re.escape(stem) + r'\w*', t['text'], re.I))
            if matched:
                hits.append({'session':s,'dia_id':dia_id,'speaker':t['speaker'],'text':t['text'],'matched_terms':matched})
    return hits

def main():
    samples = json.loads((ROOT/'locomo3_source.json').read_text())
    compiled, report = [], []
    for s in samples:
        sid = s['sample_id']
        cases = json.loads((WORK/(sid+'-A.json')).read_text())['cases'] + json.loads((WORK/(sid+'-native.json')).read_text())
        errors = check_cases(s,cases)
        report.append({'sample_id':sid,'errors':errors,'later_mentions':{x.get('evo_id',x['topic_slot']):later_mentions(s,x) for x in cases}})
        if not errors:
            built = compile_sample(s,cases)
            check_compiled(s,built)
            compiled.append(built)
        print(sid, json.dumps(errors), flush=True)
    save(WORK/'validation.json', report)
    if len(compiled) == 3:
        save(WORK/'locomo3_minidev.draft.json', compiled)
        print('Compiled 30 cases; semantic review required before final publication.')

if __name__ == '__main__':
    main()
