"""Replay captured v1 refiner candidates with the repaired native TiMem refiner."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import re
import sys

import httpx

from common import BASE, OUT, digest, read, save
from empty_memory import DEST
from timem_refiner_compat import TEMPLATES, install


def main():
    sys.path.insert(0,str(BASE/'src'))
    from timem_bootstrap import configure
    config = configure(database='timem_minidev_refiner_replay', collection='timem_minidev_refiner_replay',
                       transport='local-api', dataset='locomo')
    from timem.utils.retrieval_config_manager import get_retrieval_config_manager
    from timem.utils.prompt_manager import get_prompt_manager
    from timem.workflows.retrieval_nodes.memory_refiner import MemoryRefiner
    native_parse = MemoryRefiner._parse_json_response
    install(config.config_dir/'datasets'/'locomo')
    refiner = MemoryRefiner.__new__(MemoryRefiner)
    refiner.logger = logging.getLogger(__name__)
    refiner.prompt_manager = get_prompt_manager()
    refiner.refiner_config = get_retrieval_config_manager(force_reinit=True).get_config()['memory_refiner']
    assert refiner.refiner_config['prompt_templates'] == TEMPLATES
    refiner._validate_prompt_templates()
    marker = 'You are a memory refiner. Refine and return'
    recorded = set()
    for path in (OUT/'timem/answers').glob('*.json'):
        row = read(path)
        for key in row['scope']['transport_calls']:
            receipt = OUT/'timem/calls'/(key+'.json')
            req = read(receipt)['request']
            if req['messages'][0]['content'].startswith(marker):
                recorded.add(key)

    target = DEST/'timem_refiner_replay'
    def classify(parse, text, total):
        try:
            result = parse(refiner, text)
            ok, validation = refiner._validate_result(result, total)
        except (json.JSONDecodeError, TypeError, ValueError):
            return 'parse_error', None
        return ('valid' if ok else validation), result

    with httpx.Client(timeout=180, trust_env=False) as client, ThreadPoolExecutor(4) as executor:
        def run(key):
            old = read(OUT/'timem/calls'/(key+'.json'))
            old_prompt = old['request']['messages'][0]['content']
            prefix, _, tail = old_prompt.partition('\n\nMemory list:\n')
            question = prefix.split('\n\nQuestion: ',1)[1]
            formatted_memories = tail.rsplit('\n\nOutput format:',1)[0]
            ids = [int(i) for i in re.findall(r'^\[(\d+)-L[1-5]\]',formatted_memories,re.M)]
            assert ids == list(range(1,len(ids)+1))
            before = old['response']['choices'][0]['message']['content']
            original_status, _ = classify(native_parse, before, len(ids))
            parser_only, _ = classify(MemoryRefiner._parse_json_response, before, len(ids))
            # Determine the original complexity from the v1 question's execution metadata.
            complexity = complexity_by_call[key]
            template_name = refiner._get_prompt_template_by_complexity(complexity)
            assert template_name == TEMPLATES[f'complexity_{complexity}']
            template = refiner.prompt_manager.get_prompt(template_name)
            prompt = template.format(question=question,numbered_memories=formatted_memories,
                                     total_count=len(ids),complexity_desc='')
            request = copy.deepcopy(old['request'])
            request['messages'][0]['content'] = prompt
            path = target/'calls'/(key+'.json')
            if path.exists():
                replay = read(path)
                assert replay['request'] == request
                return replay
            endpoint = f'http://127.0.0.1:{18200+int(key[0],16)%2}/v1/chat/completions'
            response = client.post(endpoint,json=request)
            response.raise_for_status()
            completion = response.json()
            after = completion['choices'][0]['message']['content']
            repaired, selected = classify(MemoryRefiner._parse_json_response,after,len(ids))
            assert completion['model']=='Qwen3-8B'
            result = {'original_call':key,'request':request,'response':completion,'complexity':complexity,
                      'template':template_name,'original_status':original_status,'parser_only_status':parser_only,
                      'repaired_status':repaired,'parsed':selected}
            save(path,result)
            return result

        complexity_by_call = {}
        for path in (OUT/'timem/answers').glob('*.json'):
            row = read(path)
            calls = recorded.intersection(row['scope']['transport_calls'])
            if not calls:
                continue
            contexts = row['retrieved_context']
            levels = {view['retrieval_metadata']['query_complexity'] for view in contexts}
            assert len(levels)==1, (path,levels)
            for key in calls:
                level, = levels
                assert complexity_by_call.setdefault(key,level)==level
        results = list(executor.map(run,sorted(recorded)))
    summary = {'unique_calls':len(results)}
    for field in ('original_status','parser_only_status','repaired_status','template'):
        summary[field] = dict(Counter(item[field] for item in results))
    summary['scope'] = 'Captured unique v1 refiner calls; same candidate lists, native templates, local Qwen3-8B. No end-to-end score.'
    save(target/'summary.json',summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
