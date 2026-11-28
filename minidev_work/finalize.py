"""Publish the reviewed 30-case dataset and an auditable validation receipt."""
import hashlib
from collections import Counter
from pipeline import *
from validate import check_cases, compile_sample, check_compiled, index, number

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    originals=json.loads((ROOT/'locomo3_source.json').read_text())
    output=[]
    case_rows=[]
    reviews=[]
    for sample in originals:
        sid=sample['sample_id']
        cases=json.loads((WORK/(sid+'-A.json')).read_text())['cases']+json.loads((WORK/(sid+'-native.json')).read_text())
        errors=check_cases(sample,cases)
        if errors:
            raise ValueError(json.dumps(errors))
        round_name={'conv-41':'r4','conv-47':'r3','conv-48':'r5'}[sid]
        path=WORK/(sid+'-review-'+round_name+'.json')
        review=json.loads(path.read_text())
        resolution=None
        if sid=='conv-48':
            resolution=json.loads((WORK/'conv-48-final-resolution.json').read_text())
            assert not resolution['remaining_issues']
            assert {p['evo_id'] for p in resolution['patches']} == {
                'conv-48_gradual_drift_01','conv-48_emotional_noise_02'}
            assert {x['evo_id'] for x in review['reviews'] if not x['pass']} == {'conv-48_gradual_drift_01'}
            assert len(review['cross_case_issues'])==1 and 'conv-48_emotional_noise_02' in review['cross_case_issues'][0]
        else:
            assert review['overall_pass'] is True and not review['cross_case_issues'], sid+' review not passed'
        assert {x['evo_id'] for x in review['reviews']} == {x['evo_id'] for x in cases}
        assert all((x['pass'] is True and not x['issues']) or
                   (resolution and x['evo_id']=='conv-48_gradual_drift_01') for x in review['reviews'])
        compiled=compile_sample(sample,cases)
        check_compiled(sample,compiled)
        matched_receipt=False
        for receipt_path in (WORK/'calls').glob(sid+'-review-'+round_name+'-*.json'):
            receipt=json.loads(receipt_path.read_text())
            if receipt['response']['choices'][0]['finish_reason']!='stop':
                continue
            reviewed=json.loads(receipt['request']['messages'][0]['content'].split('INPUT:\n',1)[1])
            reviewed_result=json.loads(receipt['response']['choices'][0]['message']['content'])
            reviewed_compiled=compile_sample(sample,reviewed['cases'])
            corrected_cases=copy.deepcopy(reviewed['cases'])
            if resolution:
                for patch in resolution['patches']:
                    target=next(c for c in corrected_cases if c['evo_id']==patch['evo_id'])
                    for segment in patch['path'][:-1]:target=target[segment]
                    key=patch['path'][-1]
                    assert target[key]==patch['old']
                    target[key]=patch['new']
            if (corrected_cases==cases and reviewed['merged_conversation']==reviewed_compiled['conversation']
                    and reviewed_result==review):
                matched_receipt=True
        assert matched_receipt, sid+' final inputs do not match reviewed payload'
        all_idx=index(compiled)
        for case in compiled['evolution_qa']:
            # Every baseline is available by every evaluation cut. Later drift triggers
            # are intentionally hidden at stage 1; other cases require all triggers.
            for q in case['qa_pairs']:
                cutoff=number(q['query_after_session'])
                assert all(number(all_idx[i][0]) <= cutoff for i in case['baseline_evidence'])
                if not (case['evo_type']=='gradual_drift' and q['sub_type']=='after_stage_1'):
                    assert all(number(all_idx[i][0]) <= cutoff for i in case['trigger_evidence'])
            if case['evo_type']=='implicit_ripple':
                assert all('_inj_' not in i for i in case['trigger_evidence'])
                assert case['source'] in ('natural','event_anchored')
                assert all(('_inj_' in i) == (case['source']=='event_anchored') for i in case['baseline_evidence'])
            case_rows.append({'sample_id':sid,'evo_id':case['evo_id'],'evo_type':case['evo_type'],
                              'topic_slot':case['topic_slot'],'source':case.get('source','synthetic_evolution'),
                              'query_cuts':[q['query_after_session'] for q in case['qa_pairs']]})
        output.append(compiled)
        reviews.append({'sample_id':sid,'review_path':str(path.relative_to(ROOT)),
                        'review_sha256':sha(path),'model_overall_pass':review['overall_pass'],
                        'local_resolution':resolution,'final_status':'all_findings_resolved'})
    assert len(case_rows)==30
    assert Counter(x['evo_type'] for x in case_rows)==Counter({k:6 for k in (
        'causal_shift','gradual_drift','emotional_noise','bounded_temporary','implicit_ripple')})
    ids=[x['evo_id'] for x in case_rows]
    assert len(set(ids))==len(ids)
    calls=[]
    for path in sorted((WORK/'calls').glob('*.json')):
        obj=json.loads(path.read_text())
        response=obj['response']
        assert response['model']==MODEL
        calls.append({'path':str(path.relative_to(ROOT)), 'sha256':sha(path),
                      'model':response['model'],'response_id':response.get('id'),
                      'finish_reason':response['choices'][0]['finish_reason'],
                      'usage':response.get('usage',{})})
    final=ROOT/'locomo3_minidev.json'
    save(final,output)
    loaded=json.loads(final.read_text())
    for original,compiled in zip(originals,loaded):check_compiled(original,compiled)
    injection_count=sum('_inj_' in i for s in output for i in index(s))
    qa_count=sum(len(x['qa_pairs']) for s in output for x in s['evolution_qa'])
    selection=json.loads((ROOT/'locomo3_selection.json').read_text())
    assert sha(selection['source_path'])==selection['source_sha256'], 'Original source changed'
    selection.update(generation_status='complete',model_calls=len(calls),generated_evolution_cases=30,
                     output_written=True,working_proxy=PROXY)
    save(ROOT/'locomo3_selection.json',selection)
    report={
        'status':'complete','dataset':final.name,'dataset_sha256':sha(final),
        'source_path':selection['source_path'],'source_sha256':selection['source_sha256'],
        'selection_rule':selection['selection_rule'],'selected_conversations':selection['ranking'][:3],
        'model':MODEL,'endpoint':ENDPOINT,'proxy':PROXY,
        'conversation_count':3,'evolution_case_count':30,'qa_count':qa_count,
        'injected_turn_count':injection_count,'counts_by_type':dict(Counter(x['evo_type'] for x in case_rows)),
        'ripple_source_counts':dict(Counter(x['source'] for x in case_rows if x['evo_type']=='implicit_ripple')),
        'accepted_user_amendments':{
            'minimum_ripple_session_gap':1,
            'explicit_real_event_may_create_indirect_constraint':True,
            'event_anchored_early_baseline_injection_allowed':True,
            'original_trigger_never_rewritten':True},
        'checks':{
            'original_turns_order_and_metadata_preserved':True,
            'only_new_top_level_field_is_evolution_qa':True,
            'two_cases_per_type_per_conversation':True,
            'ten_distinct_topic_slots_per_conversation':True,
            'evidence_ids_resolve':True,'ids_unique_even_after_suffix_removal':True,
            'no_future_evidence_needed_at_query_cut':True,
            'gradual_stage_gaps_at_least_two_sessions':True,
            'noise_qa_exactly_two_sessions_later':True,
            'temporary_calendar_dates_and_session_windows_match':True,
            'native_ripple_all_original':True,'event_anchored_ripple_only_baseline_synthetic':True,
            'full_later_dialogue_semantic_review_completed':True,
            'all_semantic_review_findings_resolved':True},
        'runtime_contract':{
            'memory_input':'conversation only, through query_after_session inclusive',
            'excluded_annotation_fields':['qa','evolution_qa','event_summary','observation','session_summary'],
            'id_sanitization':'remove _inj_ and everything after it from dia_id; keep list order',
            'scope_window':'inclusive first/last sessions within the stated calendar window',
            'post_scope_expected_action_REVERT':'automatic expiry restoring the earlier fact, not an extra injected update',
            'legacy_qa':'preserved for compatibility; use evolution_qa for this benchmark'},
        'review_limitations':'Draft benchmark reviewed by GPT6Luna and the constructing assistant; not an independent human annotation study. No TiMem/A-MEM/Nemori benchmark run was performed.',
        'semantic_reviews':reviews,'case_inventory':case_rows,'model_call_receipts':calls,
        'reported_total_api_cost_usd':sum(c['usage'].get('cost',0) or 0 for c in calls),
        'current_case_input_hashes':{str(p.relative_to(ROOT)):sha(p) for sid in selection['selected_sample_ids']
                                   for p in [WORK/(sid+'-A.json'),WORK/(sid+'-native.json')]}}
    save(ROOT/'locomo3_minidev.audit.json',report)
    print(json.dumps({k:report[k] for k in ('status','conversation_count','evolution_case_count','qa_count','injected_turn_count','ripple_source_counts','dataset_sha256')},indent=2))

if __name__=='__main__':main()
