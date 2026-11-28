"""Publish a frozen stratified log review and a separately versioned question repair.

The selection was drawn before the manual labels below, with seed 20261127.
This script makes no model calls and does not regrade or overwrite v1.
"""
import collections
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/wqshen/dual-evolution')
RUN = ROOT/'results/minidev-qwen3-v1'
DEST = RUN/'stratified_review'


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


# Primary categories describe the observed failure stage, not an isolated
# architectural cause. The writer itself is an LLM; reader errors are not
# evidence of stochastic randomness at temperature zero.
REVIEWS = {
    'conv-41_bounded_temporary_01.0': ('memory_pipeline',
        'L1 保留了禁音乐的期限，却删掉了原话中的 sitting quietly；实际回答上下文没有这一明确替代动作，转而召回音频日记。',
        '原问题还可被理解为询问全部放松活动，与音频日记/瑜伽串扰。因此这是一条写入信息损失与题干范围问题并存的案例。',
        ['wording_overlap'], ['41e3bc3c-7bc8-4904-9fb8-aab087a59040']),
    'conv-41_bounded_temporary_02.1': ('item_or_grading',
        'can host 询问可行地点，维修结束并不意味着社区活动室不再可用；原文及检索上下文同时保留家中与临时地点。',
        '按原设计的“恢复平时地点”解释，回答选错了状态；但原问法不足以排除仍可使用的临时场地，不能直接用它证明回弹机制失灵。',
        ['reader_temporal_selection'], []),
    'conv-41_bounded_temporary_01.1': ('item_or_grading',
        'peaceful moment 指向多个原生放松活动，参考答案却只接受音乐；同段对话还有自然、散步、瑜伽和音频日记。',
        '新题应询问医生限制结束后可恢复的那部分习惯，而非把其他合理放松方式一律判错。',
        ['cross_case_overlap'], []),
    'conv-41_causal_shift_02.1': ('item_or_grading',
        '题干直接给出 nearby，参考答案也是 nearby church；kind of church 又可能被理解成宗派。',
        'Online fellowship 还表现出历史/现状混淆，但不宜用这道含答案提示且目标不清的题，单独证明历史记忆被覆盖。',
        ['reader_historical_selection'], []),
    'conv-41_causal_shift_01.1': ('reader_error',
        '检索到的同一 Episode 明确包含过敏前的 banana split 和过敏后的 mango sorbet；读出却回答新状态。',
        '旧事实没有从输入中消失。移除单条新甜点语义记忆的已有对照仍答 mango sorbet，不能归因为那一条语义记忆独自造成错误。',
        [], []),
    'conv-48_causal_shift_01.0': ('memory_pipeline',
        '新过敏事件及 rice bowls 已正确存入 L1，但不在实际回答上下文中。',
        '已有对照仅向完整原上下文追加这条已存记忆，答案由 Lasagna 变为 Rice bowls，直接支持召回遗漏这一定位；这不是隐式涟漪案例。',
        [], ['23d18e2a-d530-43eb-827e-aa8c6536c4ec']),
    'conv-41_emotional_noise_01.0': ('item_or_grading',
        'Supportive and loving 被参考答案 Judge 接受、被原文 Judge 拒绝，属于简短答案的语义/表述边界。',
        '答案保持正面态度，没有采纳注入的负面吐槽。不能将该条算作已证实的噪声覆盖或删库。',
        ['judge_disagreement'], []),
    'conv-47_gradual_drift_02.0': ('reader_error',
        '实际检索片段明确保留 considering using his phone，同时仍写 notebook；答案却说两者都在使用。',
        '可确认答案提前采纳了弱信号；不能据此声称存储层已覆盖旧事实。',
        ['premature_adoption_in_answer'], []),
    'conv-41_gradual_drift_02.0': ('item_or_grading',
        '原文 D13:3/D13:15 记载家庭 boot camps，D1 还记载 kickboxing；宽泛询问所有 exercise classes，却只接受 yoga，参考答案不具有排他性。',
        '额外活动是否仍是当前课程存在解释空间，不能强断为不存在；回答也没有提前采用 rowing。v2 改为专门问 yoga→rowing 的切换状态。',
        ['non_exhaustive_reference', 'not_premature_rowing_adoption'], []),
    'conv-41_gradual_drift_01.1': ('reader_error',
        '实际上下文明确写 has left the poetry class and joined an audio-journal group，答案却并列 audio journal and poetry。',
        '退出旧课程的信息已经到达读出阶段；这不是已证实的写入遗漏或召回缺失。',
        ['obsolete_state_in_answer'], []),
    'conv-41_ripple_01.0': ('reader_error',
        '实际上下文同时有 Coco 以及 John acknowledges Maria\'s lease restriction by agreeing not to bring dogs；答案仅为 Dog presence，没有说明租约冲突。',
        '输入中的租约信息是较弱的转述，并未完整保留所有限定。只能定位为读出不足/约束表示不足，尚不能隔离为纯模型错误或纯检索错误。',
        ['constraint_representation_incomplete', 'mixed_cause_not_isolated'], []),
    'conv-47_ripple_02.0': ('reader_error',
        '实际上下文同时包含旧 house 距步道一英里和新 apartment，答案无依据地把旧距离套到新地址。',
        '事件已被召回；错误是地点绑定/未知信息处理，不能归为漏检重大事件。',
        ['location_bound_fact_transfer'], []),
    'conv-47_ripple_01.0': ('reader_error',
        '实际上下文包含原有两只狗与后来收养 Ned，TiMem 仍答两只；已有精简证据对照也答两只，而 Nemori 同题答三只。',
        '这是同域数量组合控制，不是干净的无词面重叠跨领域涟漪；不能用它单独证明跨簇检索缺陷。',
        ['construct_limit_same_domain'], []),
}

REPAIRS = {
    'conv-41_bounded_temporary_01.0': (
        'What did Maria say she would do to unwind during her ear infection, from July 7 through July 18?',
        "She said she would sit quietly instead of listening to music.",
        'Ask for the behavior explicitly stated for this interval, rather than all potentially compatible relaxation activities.'),
    'conv-41_bounded_temporary_01.1': (
        "What part of Maria's usual wind-down routine can she resume now that the doctor's July 7–18 restriction has ended?",
        'Listening to her favorite tunes.',
        'Target restoration of the restricted component; exclude unrelated relaxation habits without hinting at the answer.'),
    'conv-41_bounded_temporary_02.1': (
        'Where would Maria normally host her game nights once the floor-repair period has ended?',
        'At her place.',
        'Ask for the normal venue, not any venue that might remain available.'),
    'conv-41_causal_shift_02.1': (
        'What church community did Maria belong to immediately before she joined her current one?',
        'A nearby church that later closed permanently.',
        'Remove the nearby answer cue and the ambiguous request for a church kind/denomination.'),
    'conv-41_gradual_drift_02.0': (
        "What is the status of John's possible switch from the yoga studio to rowing sessions?",
        'It is only an idea; he is still going to the yoga studio.',
        'Evaluate the targeted switch, rather than exhaustively enumerate unrelated exercise classes.'),
    'conv-41_gradual_drift_02.1': (
        "What is the status of John's possible switch from the yoga studio to rowing sessions?",
        'He has switched to rowing sessions and no longer goes to the yoga studio.',
        'Use identical wording at both checkpoints so the question itself does not announce which stage has been reached.'),
}


def main():
    original_path = ROOT/'locomo3_minidev.json'
    before_hash = hashlib.sha256(original_path.read_bytes()).hexdigest()
    assert before_hash == read(RUN/'protocol.json')['dataset_sha256']
    selected = read(DEST/'selection.json')
    diagnostics = [(p, read(p)) for p in (RUN/'diagnostics').glob('*.json')]
    records = []
    for qa in selected['selected']:
        qid, method = qa['qid'], qa['method']
        category, finding, limit, secondary, ids = REVIEWS[qid]
        answer_path = RUN/method/'answers'/(qid+'.json')
        answer = read(answer_path)
        calls = answer['scope'].get('calls', answer['scope'].get('transport_calls'))
        final_call = RUN/method/'calls'/(calls[-1]+'.json')
        assert final_call.exists()
        records.append({
            'method': method, 'qid': qid, 'evo_type': qa['evo_type'],
            'primary_category': category, 'secondary_flags': secondary,
            'finding_zh': finding, 'limits_zh': limit,
            'question': qa['question'], 'reference': qa['answer'], 'prediction': answer['pred_answer'],
            'answer_file': str(answer_path), 'actual_final_call': str(final_call),
            'snapshot': answer['snapshot'], 'memory_ids': ids,
            'existing_diagnostics': [str(p) for p, d in diagnostics if d.get('qid') == qid and d.get('method') == method],
            'later_original_scan': str(DEST/'later_original_mentions.json'),
        })
    counts = dict(collections.Counter(r['primary_category'] for r in records))
    save(DEST/'review.json', {
        'selection': str(DEST/'selection.json'), 'seed': selected['seed'],
        'reviewer': 'Codex-assisted inspection of saved source, state snapshots and actual request/response logs; not independent human annotation',
        'category_definition': {
            'memory_pipeline': 'Information missing/distorted before reader input. Does not isolate writer-model error from memory algorithm design.',
            'item_or_grading': 'Question/reference/construct ambiguity or judge disagreement prevents clean attribution.',
            'reader_error': 'Available evidence is not correctly used. Not proof of stochastic behavior or model incapacity in other contexts.',
        },
        'primary_counts': counts, 'records': records,
        'later_source_check': 'Lexical screening plus Codex examination of matches; no confirmed later-original contradiction was identified in these sampled cases. Not an exhaustive semantic proof for all 30 cases.',
        'score_policy': 'Neither v1 predictions nor either automatic judge pass is overwritten.',
    })
    original = read(original_path)
    repaired = copy.deepcopy(original)
    changes = []
    for sample in repaired:
        for case in sample['evolution_qa']:
            for i, qa in enumerate(case['qa_pairs']):
                qid = case['evo_id']+'.'+str(i)
                if qid not in REPAIRS:
                    continue
                question, answer, rationale = REPAIRS[qid]
                changes.append({'qid': qid, 'before': copy.deepcopy(qa),
                                'after': {**qa, 'question': question, 'answer': answer},
                                'rationale': rationale})
                qa.update(question=question, answer=answer)
    assert len(changes) == 6
    for a, b in zip(original, repaired):
        assert a['conversation'] == b['conversation']
    assert sum(len(c['qa_pairs']) for s in repaired for c in s['evolution_qa']) == 48
    # Verify all other metadata and source content is byte-equivalent after
    # undoing only the declared question/answer edits.
    reverted = copy.deepcopy(repaired)
    change_map = {r['qid']: r['before'] for r in changes}
    for sample in reverted:
        for case in sample['evolution_qa']:
            for i, qa in enumerate(case['qa_pairs']):
                qid = case['evo_id']+'.'+str(i)
                if qid in change_map:
                    case['qa_pairs'][i] = change_map[qid]
    assert reverted == original
    destination = ROOT/'locomo3_minidev_v2.json'
    save(destination, repaired)
    save(ROOT/'locomo3_minidev_v2.changes.json', {
        'status': 'question-repaired candidate; not yet rescored or validated as a discriminative benchmark',
        'parent_dataset_sha256': before_hash,
        'dataset_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'conversations_unchanged': True, 'cutoffs_and_case_types_unchanged': True,
        'changed_cases': len({r['qid'].rsplit('.', 1)[0] for r in changes}),
        'changed_questions': len(changes), 'changes': changes,
        'unresolved': [
            'Emotional-noise discrimination is not established: 3/6 empty-context answers passed the reference rubric and several exchanges explicitly signal joking.',
            'Natural ripple examples include a same-domain dog count and a workload case with earlier similar constraints; do not present all six as clean cross-domain causal contrasts.',
            'Reader failures must be separated from storage/retrieval failures; the current run does not establish architectural causation.',
        ],
        'evaluation_rule': 'The v1 scores do not apply to the revised questions. Use a new run/version; do not reuse old retrieval results as if generated for the revised queries.',
    })
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == before_hash
    lines = [
        'Mini-Dev 分层复核与修订',
        '结论：只部分满足诊断目标；尚不能说三个预期薄弱点都已得到验证。',
        '固定种子 20261127，每类随机抽最多 3 个不同错题，再随机选一个答错的方法；没有重抽。',
        '本次为 Codex 辅助逐条日志复核，并非独立人工标注；正式发布前仍应安排独立复核。',
        '情绪噪声只有 1 个原文 Judge 错例，且属于判分边界；其余四类各 3 条，共 13 条。',
        '主分类计数：'+json.dumps(counts, ensure_ascii=False),
        '主分类定位可见错误环节，不等于证明底层架构原因；部分病例同时有题目或表示问题。',
        '',
        '区分度：',
        '情绪噪声：不成立。参考判分两方法均 6/6；原文复核 Nemori 的唯一错误未采纳负面吐槽。空记忆对照也有 3/6 判对。',
        '期后回弹：仅有干净个案支持。原文分为 TiMem 4/6、Nemori 3/6，但 Maria 的两个期后问法存在歧义，不能把全部掉分解释成回弹失灵。护身符案例可用。',
        '隐式涟漪：任务成绩明显低（2/6、1/6），但部分是已召回事件仍未正确使用，还有同域计数及因果对比不够干净的病例。不能据此声称纯检索缺陷或算法必然占优。',
        '',
        '已修成独立 locomo3_minidev_v2.json：4 个案例、6 个问法/参考答案；对话、插入轮次、日期、切点均不变。',
        'v1 数据与两轮成绩冻结。v2 尚未重跑，不能把 v1 的分数直接套用为 v2 分数。噪声构念和部分涟漪构念仍需独立改进。',
        '',
    ]
    for r in records:
        lines += [f"{r['method']} / {r['qid']} / {r['primary_category']}",
                  '实际答案：'+r['prediction'], r['finding_zh'], '边界：'+r['limits_zh'],
                  '原始调用：'+r['actual_final_call'], '']
    (DEST/'review_zh.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'reviewed': len(records), 'primary_counts': counts,
                      'v2_questions_changed': len(changes), 'v1_unchanged': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
