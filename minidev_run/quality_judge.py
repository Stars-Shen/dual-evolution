"""Method-blind GPT6Luna grading of quality controls and frozen decisions."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import aiohttp

from common import digest, read, save
from empty_memory import DEST
from judge import ENDPOINT, MODEL, PROXY, RUBRIC

from locked_rubric import LOCKED, load


async def grade(rows, directory, policy):
    key = os.environ.get('OPENROUTER_API_KEY') or Path('/tmp/dual_evolution_quality_openrouter.key').read_text().strip()
    semaphore = asyncio.Semaphore(8)
    async with aiohttp.ClientSession(headers={'Authorization': 'Bearer ' + key}, trust_env=False,
                                     timeout=aiohttp.ClientTimeout(total=120)) as client:
        async def run(row):
            payload = {k: row[k] for k in ('question', 'answer', 'prediction')}
            payload['reference_answer'] = payload.pop('answer')
            payload['candidate_answer'] = payload.pop('prediction')
            if 'criteria' in row:
                payload['item_criteria'] = row['criteria']
            request = {'model': MODEL, 'messages': [{'role':'system','content':policy},
                       {'role':'user','content':json.dumps(payload, ensure_ascii=False)}],
                       'response_format':{'type':'json_object'}, 'reasoning':{'effort':'low'}, 'max_tokens':2048}
            cache = DEST / 'judge_calls' / (digest(request) + '.json')
            async with semaphore:
                if cache.exists():
                    receipt = read(cache)['response']
                else:
                    for attempt in range(4):
                        try:
                            async with client.post(ENDPOINT, json=request, proxy=PROXY) as response:
                                response.raise_for_status()
                                receipt = await response.json()
                            break
                        except (aiohttp.ClientError, asyncio.TimeoutError):
                            if attempt == 3:
                                raise
                            await asyncio.sleep(2**attempt)
                    assert receipt['model'] == MODEL
                    for choice in receipt['choices']:
                        for field in ('reasoning','reasoning_details'):
                            choice['message'].pop(field, None)
                    save(cache, {'request':request,'response':receipt})
            choice, = receipt['choices']
            assert choice['finish_reason'] == 'stop'
            decision = json.loads(choice['message']['content'])
            assert decision['label'] in ('CORRECT','WRONG')
            output = {k: row[k] for k in ('qid','evo_type','method','prediction')}
            output.update(decision, receipt=str(cache))
            save(directory / row['method'] / (row['qid'] + '.json'), output)
            return output
        return await asyncio.gather(*(run(row) for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--criteria', type=Path)
    args = parser.parse_args()
    rows = [read(path) for method in ('timem','nemori')
            for path in sorted((DEST/args.label/method).glob('*.json'))]
    assert len(rows) == 96
    if args.criteria:
        book = load(args.criteria.with_name(args.criteria.name.replace('.rubric.json','.json')), args.criteria)
        assert book['model'] == MODEL
        criteria = book['items']
    else:
        criteria = None
    policy = LOCKED if criteria else RUBRIC
    if criteria:
        for row in rows:
            row['criteria'] = criteria[row['qid']]
            assert row['criteria']['checkpoint'] == row['query_after_session']
    label = 'locked' if criteria else 'reference'
    directory = DEST/args.label/label
    decisions = asyncio.run(grade(rows, directory, policy))
    summary = {}
    for method in ('timem','nemori'):
        subset = [row for row in decisions if row['method'] == method]
        correct = [row['qid'] for row in subset if row['label'] == 'CORRECT']
        summary[method] = {'correct':len(correct), 'n':len(subset), 'hits':correct,
                           'noise_correct':sum('_emotional_noise_' in qid for qid in correct), 'noise_n':6}
    save(directory/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
