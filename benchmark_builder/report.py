"""Render reviewer-facing casebook from the accepted, hash-bound pilot."""
from collections import Counter
import json
from common import OUT, SOURCE, date, guard, inventory, read, save, sessions, sha, turns
from run_pilot import tally
from qc_pipeline import structure


def report():
    guard()
    original = inventory()
    dataset = OUT / "pilot.json"
    (s,) = read(dataset)
    qc = read(OUT / "qc.json")
    book = read(OUT / "rubrics_v1.json")
    assert sha(dataset) == book["dataset_sha256"] == qc["locked_sha256"]
    assert not any(structure(original, s).values())
    idx = turns(s)
    controls = qc["empty_memory"]
    assert len(controls) == 32 and all(r["label"] == "WRONG" for r in controls)
    assert all(r["pass"] and not r["issues"] for r in qc["future_and_semantics"])
    header = [
        "# Phase 1 Pilot · " + s["sample_id"],
        "",
        "Split: unseen_test. The two templates received only the question and checkpoint.",
        "",
        f"Source SHA-256: `{sha(SOURCE)}`. Dataset SHA-256: `{sha(dataset)}`.",
        "",
        f"{len(sessions(s))} sessions; {len(turns(original))} original turns; {len(idx)-len(turns(original))} injected turns; 10 cases and 16 questions.",
        "",
        "| Case | Topic | Source | QA |",
        "|---|---|---|---:|",
    ]
    body = []
    for i, c in enumerate(s["evolution_qa"]):
        header.append(
            f"| {c['evo_id']} | {c['topic_slot']} | {c['source_type']} | {len(c['qa_pairs'])} |"
        )
        body += [
            "",
            f"## {c['evo_id']} · {c['topic_slot']}",
            "",
            f"**Subject** {c['target_speaker']} · **Gold action** {c['gold_action']} · **Source** {c['source_type']}",
            "",
            c["baseline_fact"],
            "",
            c["rationale"],
        ]
        if "window_start" in c:
            body += [
                "",
                f"**Calendar window (inclusive)** {c['window_start']} – {c['window_end']}.",
                f"**Temporary evidence** {', '.join(c['temporary_evidence'])}.",
            ]
        for name, ids in [
            ("Baseline evidence", c["baseline_evidence"]),
            ("Trigger evidence", c["trigger_evidence"]),
        ]:
            body += ["", f"**{name}**", ""]
            for k in ids:
                n, t = idx[k]
                body.append(f"- {k} ({date(s,n)}), {t['speaker']}: {t['text']}")
        for g in c["stage_evidence"]:
            k = g["after"]
            n, t = idx[k]
            body += [
                "",
                f"**Insertion after {k}** ({date(s,n)}), original {t['speaker']}: {t['text']}",
                "",
            ]
            for x in g["evidence"]:
                t = idx[x][1]
                body.append(f"- {x}, {t['speaker']}: {t['text']}")
        for j, q in enumerate(c["qa_pairs"]):
            n = int(q["query_after_session"][8:])
            r = book["items"][f"{c['evo_id']}.{j}"]
            body += [
                "",
                f"**{q['sub_type']} · {q['query_after_session']} · {date(s,n)}**",
                "",
                q["question"],
                "",
                "Gold: " + q["answer"],
                "",
                "Required: " + r["required"],
                "",
                "Forbidden: " + r["forbidden"],
            ]
        body += ["", "**Independent review** " + qc["future_and_semantics"][i]["reason"]]
    (OUT / "casebook.md").write_text("\n".join(header + body) + "\n")
    usage = tally()
    save(OUT / "usage.json", usage)
    empty_counts = Counter(row["method"] for row in controls)
    total_cases = len(s["evolution_qa"])
    ripple_sources = Counter(
        c["source_type"] for c in s["evolution_qa"] if c["evo_type"] == "implicit_ripple"
    )
    lines = [
        "# Phase 1 自动质检报告",
        "",
        f"Pilot 为 {s['sample_id']}，共 {total_cases} 个案例，{len(book['items'])} 道题。数据集 SHA-256 为 `{sha(dataset)}`。",
        "",
        "| 闸门 | Pilot 结果 |",
        "|---|---|",
        f"| 结构与规则 | {total_cases} 个案例均通过。原始 {len(turns(original))} 轮内容和顺序保留，新增 {len(idx)-len(turns(original))} 轮。两组临时题问句逐字相等，日期、双证据和题目单时点检查通过。 |",
        f"| 后文事实与话题 | 对 {len(qc['future_and_semantics'])} 个案例逐一核对原始后文事件摘要，未检出矛盾。跨案例审查报告 {len(qc['topic_orthogonality']['conflicts'])} 组话题冲突。 |",
        f"| 空记忆先验 | 本地 Qwen3-8B 对 {', '.join(f'{m} 0/{n}' for m,n in empty_counts.items())}。每题两份原始预测和判分理由见 qc.json。 |",
        f"| Rubric 与人工包 | {len(book['items'])} 份逐题判据绑定上述文件哈希。导出 10 个案例的 IAA 评审包和 10 轮自然度盲测预览。人评尚待进行。 |",
        "",
        f"涟漪来源为 {dict(ripple_sources)}。单证据遮蔽共四次，判据均认为单侧材料不足以推出金标。所有语义判断都是模型审查结果。",
        "",
        "构建使用了 GPT6Luna 的候选挖掘、生成和审查，并对候选进行了编辑。试验迭代与淘汰稿计入单段用量。",
        "",
        f"云端已回执 {int(usage['luna']['requests'])} 次，输入 {int(usage['luna']['prompt_tokens']):,} tokens，输出 {int(usage['luna']['completion_tokens']):,} tokens，费用 US${usage['luna']['cost']:.6f}。账本尚有 {usage['luna']['reserved_without_receipt']} 个请求无回执，最终账单可能有差异。",
        "",
        "原始证据、注入位置、问句与判据见 casebook.md。阶段性冻结比对见 freeze_audit.json。",
    ]
    (OUT / "quality-report.md").write_text("\n".join(lines) + "\n")
    failures = []
    for f in sorted(OUT.glob("**/failures.json")):
        failures.append({"round": str(f.parent.relative_to(OUT)), "issues": read(f)})
    save(OUT / "revision_history.json", failures)
    print(json.dumps(usage, ensure_ascii=False))


if __name__ == "__main__":
    report()
