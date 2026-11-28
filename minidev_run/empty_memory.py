"""Replay the two archived native reader templates with no memory content."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from common import OUT, ROOT, digest, read, save

DEST = ROOT / 'results' / 'minidev-quality'


def questions(dataset):
    for sample in read(dataset):
        for case in sample['evolution_qa']:
            for index, qa in enumerate(case['qa_pairs']):
                yield dict(qa, qid=f"{case['evo_id']}.{index}", evo_type=case['evo_type'],
                           sample_id=sample['sample_id'])


def request_for(method, qa, context=None):
    answer = read(OUT / method / 'answers' / (qa['qid'] + '.json'))
    keys = answer['scope'].get('calls', answer['scope'].get('transport_calls'))
    request = read(OUT / method / 'calls' / (keys[-1] + '.json'))['request']
    request.update(request.pop('extra_body', {}))
    message, = request['messages']
    text = message['content']
    if method == 'timem':
        header, question = 'Relevant Memories:', '\nQuestion:'
        blank = '\n\n'
    else:
        header, question = '    Episodic Memories:', '    Question:'
        blank = '\n\n    Semantic Memories:\n\n'
    lead, sep, remaining = text.partition(header)
    assert sep and question in remaining
    question_line = remaining[remaining.rindex(question):]
    assert answer['question'] in question_line
    message['content'] = lead + sep + (
        blank if context is None else '\n' + context + '\n\n'
    ) + question_line.replace(answer['question'], qa['question'], 1)
    assert request['temperature'] == 0
    assert request['chat_template_kwargs'] == {'enable_thinking': False}
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('label')
    args = parser.parse_args()
    data = list(questions(args.dataset))
    assert len(data) == 48
    with httpx.Client(trust_env=False, timeout=180) as client, ThreadPoolExecutor(6) as workers:
        def run(pair):
            method, qa = pair
            destination = DEST / args.label / method / (qa['qid'] + '.json')
            request = request_for(method, qa)
            if destination.exists():
                assert read(destination)['request'] == request
                return
            port = 18200 + int(digest(request)[0], 16) % 2
            response = client.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=request)
            response.raise_for_status()
            receipt = response.json()
            choice, = receipt['choices']
            assert receipt['model'] == 'Qwen3-8B' and choice['finish_reason'] == 'stop'
            save(destination, dict(qa, method=method, prediction=choice['message']['content'],
                                   request=request, response=receipt))
        for _ in workers.map(run, [(method, qa) for method in ('timem','nemori') for qa in data]):
            pass
    print(f'{args.label}: {len(data) * 2} empty-context completions')


if __name__ == '__main__':
    main()
