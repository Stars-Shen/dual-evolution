"""Final read-only checks of completed source ingestion, decoding and judging."""
from collections import Counter
import hashlib
import json
import re
from common import DATASET, OUT, read, save, sessions, digest
from audit_run import main as audit
from export_results import main as export
from judge import report
from locked_rubric import LOCKED, load
from source_judge import prefix


def main():
    protocol = read(OUT/'protocol.json')
    assert hashlib.sha256(DATASET.read_bytes()).hexdigest() == protocol['dataset_sha256']
    judge_protocol = read(OUT/'judge_protocol.json')
    locked = judge_protocol['version'] == 3
    judge_passes = [('judgments', 'judge_calls')]
    rubric = None
    if locked:
        rubric = load(DATASET, DATASET.with_suffix('.rubric.json'))
        assert digest(rubric) == judge_protocol['item_rubric_sha256']
        assert judge_protocol['rubric'] == LOCKED
    else:
        judge_passes.append(('judgments_source_checked', 'judge_source_calls'))
    runtime = read(OUT/'runtime_conversations.json')
    questions = read(OUT/'evaluation.json')
    conversations = {r['sample_id']: r['conversation'] for r in runtime}
    revised_turns = {}
    if locked:
        for qa in questions:
            if qa['evo_type'] != 'emotional_noise':
                continue
            conv = conversations[qa['sample_id']]
            for session in sessions(conv):
                for turn in conv[session]:
                    if turn['dia_id'] in qa['trigger_evidence']:
                        revised_turns[(qa['sample_id'], turn['dia_id'])] = turn['text']
    expected = {(cid, s) for cid, conv in conversations.items() for s in sessions(conv)}
    users = read(OUT/'timem/users.json')
    assert len({u[k] for u in users.values() for k in ('user_id', 'expert_id')}) == 6
    result = {'complete': True, 'dataset_unchanged': True, 'dataset_sha256': protocol['dataset_sha256'],
              'sessions_per_method': len(expected), 'judge_protocol_version': judge_protocol['version'],
              'methods': {}}
    if locked:
        result['item_rubric_sha256'] = judge_protocol['item_rubric_sha256']
    for method in ('timem', 'nemori'):
        root = OUT/method
        assert read(root/'status.json')['stage'] == 'complete'
        assert not (root/'failure.json').exists()
        changes = [json.loads(line) for line in (root/'memory_changes.jsonl').read_text().splitlines()]
        assert len(changes) == len(expected)
        assert {(r['sample_id'], r['session']) for r in changes} == expected
        for cid in conversations:
            initial = read(root/'snapshots'/cid/'session_1.before.json')
            assert initial and not any(initial.values()), (method, cid, 'source store not fresh')
        for cid, session in expected:
            assert (root/'snapshots'/cid/(session+'.before.json')).exists()
            assert (root/'snapshots'/cid/(session+'.after.json')).exists()
        used = set()
        if method == 'timem':
            for cid, conv in conversations.items():
                receipt = read(root/'ingestion'/(cid+'.json'))
                assert receipt['result']['success']
                assert receipt['audit']['source_errors'] == receipt['audit']['service_failures'] == 0
                assert receipt['audit']['calls']['generate_memory'] == sum((len(conv[s])+1)//2 for s in sessions(conv))
                used.update(receipt['scope']['transport_calls'])
        else:
            for row in changes:
                assert row['turns'] == len(conversations[row['sample_id']][row['session']])
                assert not row['scope']['unresolved'] and not row['scope'].get('native_errors')
                used.update(row['scope']['calls'])
        writer_calls = set(used)
        for qa in questions:
            answer = read(root/'answers'/(qa['qid']+'.json'))
            used.update(answer['scope'].get('calls', answer['scope'].get('transport_calls', [])))
            for version, cache_name in judge_passes:
                decision = read(root/version/(qa['qid']+'.json'))
                assert decision['prediction_sha256'] == digest(answer)
                receipt = read(OUT/cache_name/(decision['request_key']+'.json'))
                assert digest(receipt['request']) == decision['request_key']
                assert receipt['response']['model'] == 'openai/gpt-6-luna'
                payload = json.loads(receipt['request']['messages'][-1]['content'])
                assert payload['candidate_answer'] == answer['pred_answer']
                assert payload['question'] == qa['question'] and payload['reference_answer'] == qa['answer']
                if locked:
                    assert payload['item_criteria'] == rubric['items'][qa['qid']]
                    assert receipt['request']['messages'][0]['content'] == LOCKED
                    assert 'conversation_prefix' not in payload
                if version == 'judgments_source_checked':
                    history, ids = prefix(conversations[qa['sample_id']], int(qa['query_after_session'].split('_')[1]))
                    assert payload['conversation_prefix'] == history
                    assert set(decision['supporting_dia_ids']) <= ids
        endings = Counter(); truncated = []
        observed_revised_turns = set()
        for key in sorted(used):
            call = read(root/'calls'/(key+'.json'))
            request = call['request']
            assert request['model'] == call['response']['model'] == 'Qwen3-8B'
            assert request['temperature'] == 0
            options = request.get('chat_template_kwargs', request.get('extra_body', {}).get('chat_template_kwargs'))
            assert options == {'enable_thinking': False}
            content = json.dumps(request['messages'])
            for forbidden in ('_inj_', 'evolution_qa', 'gold_action'):
                assert forbidden not in content
            if revised_turns and key in writer_calls:
                text = '\n'.join(message['content'] for message in request['messages'])
                for turn_id, words in revised_turns.items():
                    if words in text:
                        observed_revised_turns.add(turn_id)
            for choice in call['response']['choices']:
                endings[choice['finish_reason']] += 1
                if choice['finish_reason'] != 'stop':
                    truncated.append({'call': key, 'finish_reason': choice['finish_reason']})
        result['methods'][method] = {
            'questions': len(questions), 'source_and_reader_call_receipts_checked': len(used),
            'temperature_zero_and_thinking_disabled': True, 'annotation_markers_absent': True,
            'judge_requests_match_predictions': True,
            'locked_item_criteria_verified': locked,
            'judge_source_prefixes_checked': 0 if locked else len(questions),
            'finish_reasons': dict(endings), 'non_stop_receipts': truncated,
        }
        if revised_turns:
            missing = set(revised_turns) - observed_revised_turns
            assert not missing, (method, 'revised trigger turns missing from writer receipts', missing)
            result['methods'][method]['revised_trigger_turns_observed_in_write_requests'] = [
                {'sample_id': cid, 'dia_id': did} for cid, did in sorted(observed_revised_turns)
            ]
        result['methods'][method]['session_boundary_net_changes'] = {
            table: {action: sum(len(row['changes'][table][action]) for row in changes)
                    for action in ('added', 'deleted', 'updated')}
            for table in changes[0]['changes']
        }
        if method == 'nemori':
            fields = Counter()
            for row in changes:
                for update in row['changes']['semantic_memories']['updated']:
                    changed = ','.join(sorted(k for k in update['before']
                                             if update['before'][k] != update['after'][k]))
                    fields[changed] += 1
            result['methods'][method]['semantic_updated_fields'] = dict(fields)
    audit()
    integrity = read(OUT/'integrity_audit.json')
    assert integrity['complete']
    result['operational_failures'] = {m: r['operational_failures'] for m,r in integrity['methods'].items()}
    if not locked:
        report('judgments_source_checked', 'scores_source_checked.json', 'judge_source_calls')
        assert read(OUT/'scores_source_checked.json')['complete']
    if protocol.get('timem_refiner_compatibility'):
        effective = read(OUT/'timem/retrieval_config.json')['memory_refiner']
        from timem_refiner_compat import TEMPLATES
        assert effective['enabled'] and effective['prompt_templates'] == TEMPLATES
        log = (OUT/'timem.console.log').read_text(errors='replace')
        result['timem_refiner'] = {
            'templates': effective['prompt_templates'],
            'successful_filtering_events': log.count('Memory refining complete:'),
            'fallback_events': len(re.findall(r'WARNING: Memory refining failed, falling back to no refining',log)),
            'template_fallback_events': log.count('using default prompt'),
            'json_parse_retry_events': log.count('JSON parsing failed:'),
        }
    export()
    assert read(OUT/'scores.json')['complete']
    result['snapshot_logging_granularity'] = 'Before/after each session plus net changes; TiMem inter-session backfills separately recorded. Not an exhaustive database mutation stream.'
    save(OUT/'final_audit.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
