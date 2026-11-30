"""Read frozen official LoCoMo artifacts and print a paired audit to stdout."""
from __future__ import annotations

import __future__
import ast
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
import difflib
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/v14-5015ec2-fresh/locomo10'
STEP = ROOT / 'results/v141-read36-cDiySDBs/official3'
READER = 'dual_axis_mem/dual_retriever.py'
TURN = re.compile(r'\bD\d+:\d+\b')

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['DAM_FORBID_LIVE_MODELS'] = '1'
from dual_axis_mem.config import get_config
from dual_axis_mem.dual_retriever import _annotate_deictic_dates, _format_day
from dual_axis_mem.run_orig_locomo_check import load_original_locomo_from_minidev
from dual_axis_mem.stage1_preprocess import compute_session_content_hash, parse_locomo_datetime


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reader_builders():
    """Extract only the pure message formatter from each verified source revision."""
    protocol = read(OLD.parent / 'protocol.json')
    step_hashes = dict(line.split()[::-1] for line in
                       (STEP.parent / 'source.sha256').read_text().splitlines())
    for name in ('run_orig_locomo_check.py', 'stage1_preprocess.py'):
        path = f'dual_axis_mem/{name}'
        require(sha256((ROOT / path).read_bytes()).hexdigest() == protocol['snapshot_source_hashes'][path],
                f'Official Reader caller or transport changed: {path}')
    old_src = subprocess.check_output(
        ['git', 'show', f"{protocol['git_commit']}:{READER}"], cwd=ROOT)
    builders = []
    for src, expected in [(old_src, protocol['snapshot_source_hashes'][READER]),
                          ((ROOT / READER).read_bytes(), step_hashes[READER])]:
        require(sha256(src).hexdigest() == expected, 'Reader source fingerprint mismatch')
        node, = (f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)
                 and f.name == 'build_reader_messages')
        namespace = {}
        exec(compile(ast.Module([node], []), READER, 'exec',
                     flags=__future__.annotations.compiler_flag), namespace)
        builders.append(namespace[node.name])
    return builders


def load_leaves(sample, cfg, db):
    """Select the exact unmodified official session variant in the frozen Stage 1 cache."""
    leaves = {}
    for session in sample.sessions:
        row = db.execute('SELECT leaves_json FROM session_cache WHERE sample_id=? '
                         'AND session_id=? AND content_hash=?',
                         (sample.sample_id, session.session_id,
                          compute_session_content_hash(session, cfg))).fetchone()
        require(row, f'Missing cached official session {sample.sample_id}/{session.session_id}')
        for leaf in json.loads(row[0]):
            leaves[leaf['leaf_id']] = (leaf['dia_id'], leaf['timestamp_days'])
    return leaves


class Snapshot:
    def __init__(self, path, t0, leaves):
        self.lines = defaultdict(list)
        self.states = defaultdict(set)
        self.leaves = leaves
        for state, items in read(path)['tree'].items():
            for item in items:
                day = item['valid_start_day']
                valid = set()
                for lid in item['leaf_ids']:
                    _, timestamp = leaves[lid]
                    eligible = timestamp + 1e-6 >= day
                    label = 'active_before_start' if state == 'active' and not eligible else state
                    self.states[lid].add(label)
                    if eligible:
                        valid.add(lid)
                if state == 'active':
                    stamp = _format_day(day, t0)
                    stmt = _annotate_deictic_dates(item['stmt'], t0 + timedelta(days=day))
                    line = f"- ({item['speaker']}, {item['domain']}, recorded {stamp}): {stmt}"
                    self.lines[line].append(valid)

    def inspect(self, answer, gold_turns):
        baseline = defaultdict(set)
        overrides = 0
        zone = None
        for line in answer['retrieved_context'].splitlines():
            if line.startswith('['):
                zone = line
            elif zone and zone.startswith('[ACTIVE TEMPORARY OVERRIDE') and line.startswith('- ('):
                overrides += 1
            elif zone == '[ACTIVE BASELINE]' and line.startswith('- (') and ', recorded ' in line:
                matches = self.lines.get(line)
                require(matches, f"Unmatched rendered baseline: {answer['qid']} {line}")
                # Duplicate renderings only establish turn IDs common to every candidate.
                turns = set.intersection(*({self.leaves[lid][0] for lid in ids} for ids in matches))
                for lid in set.union(*matches):
                    turn = self.leaves[lid][0]
                    if turn in turns and turn in gold_turns:
                        baseline[turn].add(lid)
        require(answer.get('scoped_override_count', overrides) == overrides, answer['qid'])
        return overrides, dict(baseline)


@dataclass
class Observation:
    correct: bool
    prediction: str
    context: str
    overrides: int
    support: dict
    judge_key: str


def observe(directory, question, gold_turns, snapshot):
    qid = question['qid']
    ans = read(directory / 'answers' / f'{qid}.json')
    judgment = read(directory / 'judgments' / f'{qid}.json')
    for field in ('qid', 'category', 'sample_id', 'evidence', 'question'):
        require(ans[field] == question[field], f'{qid} mismatched {field}')
    require(str(ans['gold_answer']) == question['answer'], f'{qid} mismatched gold answer')
    require(judgment['qid'] == qid and judgment['category'] == question['category'] and
            judgment['label'] in ('CORRECT', 'WRONG') and
            (judgment['label'] == 'CORRECT') == judgment['correct'], f'{qid} invalid judgment')
    overrides, support = snapshot.inspect(ans, gold_turns)
    return Observation(bool(judgment['correct']), ans['pred_answer'], ans['retrieved_context'],
                       overrides, support, judgment['request_key'])


def audit_prompt(builders, question, checkpoint, old, step):
    marker = '__AUDITED_MEMORY_CONTENT__'
    variants = []
    for build, obs in zip(builders, (old, step)):
        def render(context):
            return build(question, SimpleNamespace(formatted_context=context),
                         query_date_str=checkpoint)
        template = render(marker)
        actual = render(obs.context)
        require(len(template) == len(actual) == 2 and
                [m['role'] for m in template] == ['system', 'user'] and
                template[1]['content'].count(marker) == 1, 'Unexpected Reader message format')
        require([m['content'].replace(marker, obs.context) for m in template] ==
                [m['content'] for m in actual], 'Context-dependent message template')
        variants.append(template)
    differences = []
    for a, b in zip(*variants):
        if a != b:
            differences.append(''.join(difflib.unified_diff(
                (a['content'] + '\n').splitlines(True), (b['content'] + '\n').splitlines(True),
                fromfile=f"v1.4/{a['role']}", tofile=f"stepA/{b['role']}")))
    return tuple(differences)


def format_hits(obs):
    return ','.join(sorted(obs.support)) or '∅'


def main():
    builders = reader_builders()
    cfg = get_config()
    dataset, questions, _ = load_original_locomo_from_minidev(
        ROOT / 'locomo3_source.json', include_image_captions=cfg.stage1.include_image_captions,
        include_cat5=False)
    qids = {q['qid'] for q in questions}
    require(len(questions) == len(qids) == 493, 'Unexpected official Cat 1–4 sample')
    for folder in ('answers', 'judgments'):
        require({p.stem for p in (STEP / folder).glob('*.json')} == qids, folder)
    samples = {}
    db_path = OLD.parent / 'cache/stage1.sqlite'
    with closing(sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        for sample in dataset.samples:
            sid = sample.sample_id
            t0 = parse_locomo_datetime(sample.sessions[0].session_date_time)
            leaves = load_leaves(sample, cfg, db)
            snapshots = [Snapshot(d / 'snapshots' / f'{sid}_orig_final.json', t0, leaves)
                         for d in (OLD, STEP)]
            samples[sid] = (*snapshots, sample.sessions[-1].session_date_time)

    pairs = defaultdict(list)
    buckets = defaultdict(list)
    prompt_results = Counter()
    unchanged_contexts = 0
    for q in sorted(questions, key=lambda q: (q['sample_id'], int(q['qid'].rsplit('.', 1)[1]))):
        before, after, checkpoint = samples[q['sample_id']]
        gold = set(TURN.findall(str(q['evidence'])))
        old = observe(OLD, q, gold, before)
        step = observe(STEP, q, gold, after)
        row = (q, old, step)
        pairs[old.correct, step.correct].append(row)
        if old.overrides == step.overrides == 0:
            prompt_results[audit_prompt(builders, q['question'], checkpoint, old, step)] += 1
            unchanged_contexts += old.context == step.context
        if old.correct and not step.correct:
            if step.overrides:
                bucket = 'A'
            elif old.support.keys() - step.support.keys():
                bucket = 'B'
            elif not old.overrides and old.support.keys() == step.support.keys():
                bucket = 'C'
            else:
                bucket = '未覆盖'
            buckets[bucket].append(row)

    print('官方 LoCoMo Cat 1–4；行=v1.4，列=步骤 A，493 道逐题配对。')
    print('               A 对    A 错')
    for correct in (True, False):
        print('v1.4', '对' if correct else '错', *(f'{len(pairs[correct, s]):7d}' for s in (True, False)))
    for label, keys in [('R2W', (True, False)), ('W2R', (False, True))]:
        rows = pairs[keys]
        if rows:
            a, b = (mean(len(r[i].prediction.split()) for r in rows) for i in (1, 2))
            print(f'{label}: {len(rows)} 题，预测平均词数 {a:.2f} → {b:.2f}，Δ {b-a:+.2f}（空白分词）。')

    print('\nR2W 互斥归因，以步骤 A 活跃覆盖优先，再比较两版基线命中的官方 turn ID 集合。')
    print('基线命中沿用先前指标：由实际渲染基线条目的有效支持叶追到官方 turn；非单看 Source turn 引文。')
    for label in ('A', 'B', 'C', '未覆盖'):
        print(f'{label}: {len(buckets[label])}')
    lost_all = sum(not s.support for _, _, s in buckets['B'])
    print(f"B 中全部丢失 {lost_all}，部分丢失 {len(buckets['B']) - lost_all}。")
    already_scoped = sum(o.overrides > 0 for _, o, _ in buckets['A'])
    a_lost = sum(bool(o.support.keys() - s.support.keys()) for _, o, s in buckets['A'])
    print(f"A 中 v1.4 原本已有覆盖 {already_scoped} 题，同时丢失部分或全部证据 {a_lost} 题。")
    c_rows = buckets['C']
    same_answer = [(q,o,s) for q,o,s in c_rows if o.prediction == s.prediction]
    print(f"C 中两版均命中 {sum(bool(o.support) for _,o,_ in c_rows)}，"
          f"两版均未命中 {sum(not o.support for _,o,_ in c_rows)}；"
          f"上下文逐字相同 {sum(o.context == s.context for _,o,s in c_rows)}，"
          f"预测逐字相同但判分翻转 {len(same_answer)}。")
    for q, o, s in same_answer:
        req1 = read(OLD / 'judge_calls' / f'{o.judge_key}.json')['request']
        req2 = read(STEP / 'judge_calls' / f'{s.judge_key}.json')['request']
        print(q['qid'], '裁判请求相同' if req1 == req2 else '裁判请求有差异')

    print('\n双方无活跃覆盖的 Reader 模板核验（运行源码指纹 + 保存的日期、问题、上下文重建）：')
    print(f'共 {sum(prompt_results.values())} 题，系统提示词和用户模板均逐字一致 {prompt_results[()]} 题，'
          f'其中实际记忆上下文也逐字一致 {unchanged_contexts} 题。')
    print('答案快照未保存 Reader 的逐请求网络报文；此核验针对正常请求模板。')
    for diff, count in prompt_results.items():
        if diff:
            print(count, '题存在 diff：\n', ''.join(diff))

    print('\n逐题 R2W 清单（v1.4 → 步骤 A 命中的官方 turn；上下文逐字比较）：')
    for label in ('A', 'B', 'C', '未覆盖'):
        for q, old, step in buckets[label]:
            print(f"{label} {q['qid']}  {format_hits(old)} → {format_hits(step)}  "
                  f"覆盖 {old.overrides} → {step.overrides}  上下文{'相同' if old.context == step.context else '不同'}")
            if old.support.keys() - step.support.keys():
                _, after, _ = samples[q['sample_id']]
                for turn in sorted(old.support.keys() - step.support.keys()):
                    for lid in sorted(old.support[turn]):
                        states = sorted(after.states.get(lid, ()))
                        print(f'    {turn} 原支持叶 {lid} 在步骤 A 快照中的状态：{states or ["缺失"]}')
    print('\n案例 (question, gold, v1.4_pred, stepA_pred)，按会话和官方题序排列：')
    for label in ('A', 'B', 'C', '未覆盖'):
        rows = buckets[label][:5] if label == 'C' else buckets[label]
        print(f'桶 {label}，展示 {len(rows)} 题')
        for q, old, step in rows:
            print(q['qid'], json.dumps([q['question'], q['answer'], old.prediction, step.prediction],
                                       ensure_ascii=False))


if __name__ == '__main__':
    main()
