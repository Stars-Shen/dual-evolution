"""Restore shipped LoCoMo refiner templates and accept labelled memory IDs."""
import json
from pathlib import Path
import re

import yaml

TEMPLATES = {
    'complexity_0': 'memory_refiner_simple',
    'complexity_1': 'memory_refiner_hybrid',
    'complexity_2': 'memory_refiner_complex',
}
LABELLED_ID = re.compile(r'([1-9][0-9]*)-L[1-5]')
# Only recover an otherwise valid JSON object with bare labelled IDs in the
# relevant_ids array. Do not guess IDs from prose, unrelated numbers or dates.
ID_ARRAY = re.compile(r'("relevant_ids"\s*:\s*\[)([^\[\]]*)(\])')


def parse_ids(native_parse, response):
    try:
        result = native_parse(response)
    except json.JSONDecodeError:
        def quote_labels(match):
            items = [item.strip() for item in match[2].split(',')]
            if not all(re.fullmatch(r'[1-9][0-9]*(?:-L[1-5])?|"[1-9][0-9]*(?:-L[1-5])?"', item)
                       for item in items):
                return match[0]
            return match[1] + ', '.join(json.dumps(item) if LABELLED_ID.fullmatch(item)
                                        else item for item in items) + match[3]
        result = native_parse(ID_ARRAY.sub(quote_labels, response, count=1))
    if isinstance(result, dict) and isinstance(result.get('relevant_ids'), list):
        ids = []
        for value in result['relevant_ids']:
            labelled = LABELLED_ID.fullmatch(value) if isinstance(value, str) else None
            if labelled:
                value = int(labelled[1])
            elif isinstance(value, str) and re.fullmatch(r'[1-9][0-9]*', value):
                value = int(value)
            # Native validation treats bool as int and later compares raw IDs.
            if type(value) is not int:
                raise json.JSONDecodeError('Invalid relevant_ids element', response, 0)
            ids.append(value)
        result['relevant_ids'] = ids
    return result


def install(config_dir):
    """Use a per-run config copy. Leave upstream and shared configs untouched."""
    from timem.utils.prompt_manager import get_prompt_manager
    from timem.utils.retrieval_config_manager import get_retrieval_config_manager
    from timem.workflows.retrieval_nodes.memory_refiner import MemoryRefiner

    config_path = Path(config_dir)/'retrieval_config.yaml'
    config = yaml.safe_load(config_path.read_text())
    config['memory_refiner']['prompt_templates'] = dict(TEMPLATES)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    retrieval = get_retrieval_config_manager(force_reinit=True)
    if Path(retrieval.config_path).resolve() != config_path.resolve():
        raise RuntimeError(f'TiMem loaded a different retrieval config: {retrieval.config_path}')
    assert retrieval.get_config()['memory_refiner']['prompt_templates'] == TEMPLATES
    manager = get_prompt_manager()
    for name in TEMPLATES.values():
        template = manager.get_prompt(name)
        if not template:
            raise RuntimeError(f'TiMem shipped LoCoMo template missing: {name}')
        template.format(question='q', complexity_desc='c', total_count=1, numbered_memories='m')

    native_parse = MemoryRefiner._parse_json_response

    def parse(self, response):
        return parse_ids(lambda text: native_parse(self, text), response)

    def validate_templates(self):
        for name in TEMPLATES.values():
            if not self.prompt_manager.get_prompt(name):
                raise RuntimeError(f'TiMem refiner template missing: {name}')

    MemoryRefiner._parse_json_response = parse
    MemoryRefiner._validate_prompt_templates = validate_templates
