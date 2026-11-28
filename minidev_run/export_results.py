"""Export reproducible scores and unedited failure packets for manual diagnosis."""
import csv
import json
from pathlib import Path
from common import OUT,read,save,sessions,delta
from judge import report

def main():
    scores=report()
    judge_protocol=OUT/'judge_protocol.json'
    locked=judge_protocol.exists() and read(judge_protocol)['version']==3
    data={x['sample_id']:x['conversation'] for x in read(OUT/'runtime_conversations.json')}
    index={cid:{turn['dia_id']:{'session':s,'date':conv[s+'_date_time'],**turn}
                for s in sessions(conv) for turn in conv[s]} for cid,conv in data.items()}
    questions=read(OUT/'evaluation.json')
    failures=[];source_failures=[];disagreements=[]
    rows=[];source_rows=[]
    for method in ('timem','nemori'):
        # TiMem's midnight backfills happen between session hooks. Preserve
        # those updates separately so profile changes are not missed.
        transitions=[]
        for cid,conv in data.items():
            order=sessions(conv)
            for previous,current in zip(order,order[1:]):
                old=OUT/method/'snapshots'/cid/(previous+'.after.json')
                new=OUT/method/'snapshots'/cid/(current+'.before.json')
                if old.exists() and new.exists():
                    transitions.append({'sample_id':cid,'after_session':previous,'before_session':current,
                                        'changes':delta(read(old),read(new))})
        target=OUT/method/'inter_session_memory_changes.jsonl'
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in transitions))
        for qa in questions:
            root=OUT/method
            jp=root/'judgments'/(qa['qid']+'.json')
            ap=root/'answers'/(qa['qid']+'.json')
            if not jp.exists():continue
            judgment=read(jp);prediction=read(ap)
            rows.append({'method':method,'qid':qa['qid'],'sample_id':qa['sample_id'],
                         'evo_type':qa['evo_type'],'sub_type':qa['sub_type'],'source':qa['source'],
                         'cutoff':qa['query_after_session'],'correct':judgment['correct'],
                         'question':qa['question'],'gold_answer':qa['answer'],
                         'pred_answer':prediction['pred_answer']})
            sjp=root/'judgments_source_checked'/(qa['qid']+'.json')
            source_judgment=read(sjp) if sjp.exists() else None
            if source_judgment:
                source_rows.append({**rows[-1],'correct':source_judgment['correct']})
                if source_judgment['correct']!=judgment['correct']:
                    disagreements.append({'method':method,'qid':qa['qid'],'question':qa['question'],
                        'prediction':prediction['pred_answer'],'reference_judgment':judgment,
                        'source_checked_judgment':source_judgment})
            if judgment['correct'] and (source_judgment is None or source_judgment['correct']):continue
            cutoff=int(qa['query_after_session'].split('_')[1])
            evidence=[]
            for kind in ('baseline_evidence','trigger_evidence'):
                for eid in qa[kind]:
                    turn=index[qa['sample_id']][eid]
                    if int(turn['session'].split('_')[1])<=cutoff:
                        evidence.append({'role_in_case':kind,**turn})
            calls=prediction['scope'].get('calls',prediction['scope'].get('transport_calls',[]))
            changes=[]
            for session in sorted({e['session'] for e in evidence},key=lambda s:int(s.split('_')[1])):
                changes.append({'session':session,
                    'before_snapshot':str(root/'snapshots'/qa['sample_id']/(session+'.before.json')),
                    'after_snapshot':str(root/'snapshots'/qa['sample_id']/(session+'.after.json'))})
            packet={'method':method,**qa,'pred_answer':prediction['pred_answer'],'judgment':judgment,
                    'source_evidence_through_cutoff':evidence,'actual_qa_record':str(ap),
                    'actual_llm_calls':[str(root/'calls'/(key+'.json')) for key in dict.fromkeys(calls)],
                    'retrieved_context':prediction['retrieved_context'],'trigger_snapshots':changes,
                    'source_checked_judgment':source_judgment,
                    'diagnosis_status':('reference-only false error according to source-aware judge; review before use'
                        if source_judgment and source_judgment['correct'] else
                        'unreviewed; failure alone does not establish deletion or retrieval failure')}
            dest=OUT/'failure_packets'/(method+'-'+qa['qid']+'.json')
            if not judgment['correct']:
                save(dest,packet)
                failures.append({'method':method,'qid':qa['qid'],'type':qa['evo_type'],'packet':str(dest)})
            if source_judgment and not source_judgment['correct']:
                dest=OUT/'failure_packets_source_checked'/(method+'-'+qa['qid']+'.json')
                save(dest,packet)
                source_failures.append({'method':method,'qid':qa['qid'],'type':qa['evo_type'],'packet':str(dest)})
    path=OUT/'qa_scores.csv'
    if rows:
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(OUT/'failure_index.json',{'complete':scores['complete'],'failures':failures})
    if source_rows:
        with (OUT/'qa_scores_source_checked.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(source_rows[0]));writer.writeheader();writer.writerows(source_rows)
        save(OUT/'judge_disagreements.json',disagreements)
        save(OUT/'failure_index_source_checked.json',{'complete':len(source_rows)==96,'failures':source_failures})
    writer_status={m:read(OUT/m/'status.json').get('stage') for m in ('timem','nemori')
                   if (OUT/m/'status.json').exists()}
    lines=['Mini-Dev / Qwen3-8B / TiMem and Nemori',
           'Scoring status: '+('ALL 96 QUESTIONS SCORED' if scores['complete'] else 'IN PROGRESS — partial scores only'),
           'Writer status: '+json.dumps(writer_status),
           'Dataset: 30 cases, 48 questions per method, 93 sessions, 2113 turns.',
           'Temperature 0; enable_thinking=false; original author LoCoMo prompts.',
           'Session-cutoff QA is awaited before later sessions are ingested.',
           'Native adapters: local BF16 Qwen3-8B and CPU Qwen3-Embedding-0.6B.',
           'TiMem retains odd trailing turns; Nemori flushes/drains at session boundaries.',
           'Historical Fidelity is separate from the Stability/Plasticity harmonic mean.',
           ('Judge: GPT6Luna, locked per-question criteria (required and forbidden facts).'
            if locked else 'Judge: GPT6Luna, reference rubric v2.'),
           '']
    for method,result in scores['methods'].items():
        lines.append(f'{method}: {result["judged"]}/48 judged')
        for key,value in result['by_evo_type'].items():
            lines.append(f'  {key}: {value["correct"]}/{value["n"]}')
        for key,value in result['metrics'].items():
            lines.append('  '+key+': '+str(value))
    checked_path=OUT/'scores_source_checked.json'
    if checked_path.exists():
        checked=read(checked_path)
        lines+=['','UNIFORM SOURCE-AWARE CHECK (source prefix only; raw reference scores above preserved):']
        for method,result in checked['methods'].items():
            lines.append(f"  {method}: {result['overall']}; metrics={result['metrics']}")
        lines.append('  Judgment disagreements: '+str(len(disagreements))+'; see judge_disagreements.json')
        total_cost=scores['judge_usage']['cost_usd']+checked['judge_usage']['cost_usd']
        lines.append('  Combined reported judge cost: $'+str(total_cost))
        comparison=[]
        for method in ('timem','nemori'):
            for version,results in [('reference',scores),('source_checked',checked)]:
                result=results['methods'][method]
                groups={'overall':result['overall'],**result['by_evo_type'],**result['metrics']}
                for metric,value in groups.items():
                    counts=value if isinstance(value,dict) else {'score':value,'correct':None,'n':None}
                    comparison.append({'method':method,'judge_pass':version,'complete':result['complete'],
                                       'metric':metric,**counts})
        with (OUT/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['method','judge_pass','complete','metric','correct','n','score'])
            writer.writeheader();writer.writerows(comparison)
    diagnostic_receipts=[read(p)['response'].get('usage',{}) for p in (OUT/'diagnostic_judge_calls').glob('*.json')]
    if diagnostic_receipts:
        lines.append('  Separate diagnostic judge cost: $'+str(sum(r.get('cost',0) or 0 for r in diagnostic_receipts)))
    lines+=['','Judge cost (reported receipts): $'+str(scores['judge_usage']['cost_usd']),
            'Failure packets preserve exact predictions, retrieved context, source evidence and snapshot paths.',
            ('TiMem uses the shipped LoCoMo refiner templates and accepts labelled candidate IDs.'
             if read(OUT/'protocol.json').get('timem_refiner_compatibility') else
             'TiMem upstream refiner template/parser fallbacks must be disclosed, not attributed to memory evolution.'),
            'Nemori semantic generation appends new statements; prediction correction is not by itself a semantic-delete rule.',
            'The natural dog-count case shares pet vocabulary; it does not isolate cross-domain zero-overlap retrieval.']
    if locked:
        lines+=['Both stores were built from session 1 using the revised dialogue.',
                'Dataset, judge protocol, and exact screening controls are versioned separately.',
                'See final_audit.json for complete-run checks.']
    else:
        lines+=['Item caveats: benchmark_quality_notes.json.',
                'Judge v2 revision: judge_revision.json.',
                'Figure 1 materials: figure1_materials/.',
                'Empty-context diagnostic: 3/6 emotional-noise answers passed the reference judge.']
    lines+=['', 'Reviewed diagnostic records:']
    for path in sorted((OUT/'diagnostics').glob('*.json')):
        record=read(path)
        if 'diagnosis' in record:
            lines.append(f"  {record.get('method')} {record.get('qid')}: {record['diagnosis']} ({path.name})")
    (OUT/'report.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'complete':scores['complete'],'scored':len(rows),'failure_packets':len(failures)}))

if __name__=='__main__':main()
