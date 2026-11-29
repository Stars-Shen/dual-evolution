"""Batch runner and Markdown/LaTeX table generator for the 5 core Mini-Dev v3 ablations.

Features:
1. Instantiates ``Qwen3EmbeddingEncoder``, ``DebertaNLIClassifier``, ``Stage1CacheStore``,
   ``ClusterClsCacheStore``, and ``VLLMQwen3Client`` ONCE in memory and shares them across
   all ablation runs (eliminating repeated model reload overhead).
2. Crash-resumable: skips any ablation directory that already has a complete ``scores.json``
   unless ``--overwrite`` is passed, and hardlinks ``judge_calls/*.json`` across runs so
   identical candidate answers hit disk cache at zero OpenRouter cost.
3. Progressively writes ``ablation_summary.md``, ``ablation_table.tex``, and
   ``ablation_summary.json`` after each completed ablation (automatically including
   ``TiMem``, ``Nemori``, and the frozen ``main`` run for immediate paper-ready comparison).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import httpx

try:
    from .config import ABLATIONS, WORKSPACE_ROOT, DualAxisConfig, get_config
    from .event_hierarchy import ClusterClsCacheStore, DebertaNLIClassifier, NLIScorer
    from .run_minidev_v3 import (
        MiniDevStreamingRunner,
        OpenRouterLLMClient,
        _save_json,
        format_metrics_table,
        grade_with_gpt6luna,
    )
    from .stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        Qwen3EmbeddingEncoder,
        Stage1CacheStore,
        VLLMQwen3Client,
        load_and_sanitize_dataset,
    )
except ImportError:
    from config import ABLATIONS, WORKSPACE_ROOT, DualAxisConfig, get_config
    from event_hierarchy import ClusterClsCacheStore, DebertaNLIClassifier, NLIScorer
    from run_minidev_v3 import (
        MiniDevStreamingRunner,
        OpenRouterLLMClient,
        _save_json,
        format_metrics_table,
        grade_with_gpt6luna,
    )
    from stage1_preprocess import (
        AsyncLLMClient,
        EmbeddingEncoder,
        Qwen3EmbeddingEncoder,
        Stage1CacheStore,
        VLLMQwen3Client,
        load_and_sanitize_dataset,
    )


PRIMARY_ABLATIONS: Tuple[str, ...] = (
    'wo_event_axis',
    'wo_belief_gate',
    'wo_staged_buffer',
    'wo_ripple_materialization',
    'wo_hard_read_mask',
)

ABLATION_LABELS: Dict[str, str] = {
    'timem': 'TiMem (Qwen3-8B)',
    'nemori': 'Nemori (Qwen3-8B)',
    'main': 'Dual-Axis v1.3 (Full)',
    'wo_event_axis': 'w/o Event Axis',
    'wo_belief_gate': 'w/o Belief Gate',
    'wo_staged_buffer': 'w/o Staged Buffer',
    'wo_ripple_materialization': 'w/o Channel-B Ripple',
    'wo_hard_read_mask': 'w/o Hard Read Mask',
    'diag_single_channel': 'w/o Channel-B Bypass',
    'diag_no_staged_entailment': 'w/o Staged Entailment',
    'diag_noisy_or': 'Noisy-OR Belief Fusion',
}

EVO_TYPES_ORDER: Tuple[str, ...] = (
    'causal_shift',
    'gradual_drift',
    'bounded_temporary',
    'emotional_noise',
    'implicit_ripple',
)


def _hardlink_judge_cache(src_dir: Path, dst_dir: Path) -> int:
    src_calls = Path(src_dir) / 'judge_calls'
    if not src_calls.is_dir():
        return 0
    dst_calls = Path(dst_dir) / 'judge_calls'
    dst_calls.mkdir(parents=True, exist_ok=True)
    linked = 0
    for f in src_calls.glob('*.json'):
        target = dst_calls / f.name
        if target.exists():
            continue
        try:
            os.link(f, target)
            linked += 1
        except OSError:
            target.write_bytes(f.read_bytes())
            linked += 1
    return linked


def _pct(val: Optional[float]) -> str:
    return f'{val * 100.0:.2f}%' if val is not None else '—'


def _num_pct(val: Optional[float]) -> str:
    return f'{val * 100.0:.1f}' if val is not None else '--'


def _extract_row(key: str, scores: Mapping[str, Any]) -> Dict[str, Any]:
    ov = scores.get('overall') or {}
    m = scores.get('metrics') or {}
    ps = scores.get('paired_success') or {}
    by_evo = scores.get('by_evo_type') or {}
    return {
        'key': key,
        'label': ABLATION_LABELS.get(key, key),
        'overall': ov.get('score'),
        'overall_correct': ov.get('correct'),
        'overall_n': ov.get('n'),
        'plasticity': (m.get('Plasticity') or {}).get('score'),
        'stability': (m.get('Stability') or {}).get('score'),
        'sp_f1': m.get('SP-F1'),
        'historical': (m.get('Historical Fidelity') or {}).get('score'),
        'paired': ps.get('score'),
        'action_f1': m.get('Action-F1'),
        'evo_types': {et: (by_evo.get(et) or {}).get('score') for et in EVO_TYPES_ORDER},
    }


def load_baseline_rows(baseline_scores_path: Path) -> List[Dict[str, Any]]:
    if not Path(baseline_scores_path).is_file():
        return []
    data = json.loads(Path(baseline_scores_path).read_text(encoding='utf-8'))
    methods = data.get('methods') or {}
    rows: List[Dict[str, Any]] = []
    for k in ('timem', 'nemori'):
        if k in methods:
            rows.append(_extract_row(k, methods[k]))
    return rows


def format_ablation_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    main_row = next((r for r in rows if r['key'] == 'main'), None)
    main_ov = main_row['overall'] if main_row else None

    header = (
        '| Method / Variant | Overall | Δ Overall | Plasticity | Stability | SP-F1 | '
        'Hist. | Paired | Act-F1 | Causal | Drift | Scoped | Noise | Ripple |\n'
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | '
        ':---: | :---: | :---: | :---: | :---: |'
    )
    lines = ['# Mini-Dev v3 Ablation Study Summary\n', header]
    for r in rows:
        ov = r['overall']
        if r['key'] == 'main' or ov is None or main_ov is None:
            delta_str = '—'
        else:
            delta_str = f'{(ov - main_ov) * 100.0:+.2f}%'
        ev = r['evo_types']
        label = f"**{r['label']}**" if r['key'] == 'main' else r['label']
        ov_cell = (
            f"{r['overall_correct']}/{r['overall_n']} ({_pct(ov)})"
            if r.get('overall_correct') is not None
            else _pct(ov)
        )
        lines.append(
            f"| {label} | {ov_cell} | {delta_str} | {_pct(r['plasticity'])} | "
            f"{_pct(r['stability'])} | {_pct(r['sp_f1'])} | {_pct(r['historical'])} | "
            f"{_pct(r['paired'])} | {_pct(r['action_f1'])} | "
            f"{_pct(ev.get('causal_shift'))} | {_pct(ev.get('gradual_drift'))} | "
            f"{_pct(ev.get('bounded_temporary'))} | {_pct(ev.get('emotional_noise'))} | "
            f"{_pct(ev.get('implicit_ripple'))} |"
        )
    return '\n'.join(lines) + '\n'


def format_ablation_latex(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\small',
        r'\begin{tabular}{lccccccc|ccccc}',
        r'\toprule',
        r'\textbf{Method / Ablation} & \textbf{Overall} & \textbf{Plast.} & \textbf{Stab.} & '
        r'\textbf{SP-F1} & \textbf{Hist.} & \textbf{Paired} & \textbf{Act-F1} & '
        r'\textbf{Causal} & \textbf{Drift} & \textbf{Scoped} & \textbf{Noise} & \textbf{Ripple} \\',
        r'\midrule',
    ]
    inserted_mid = False
    for r in rows:
        if not inserted_mid and r['key'] == 'main' and any(x['key'] in ('timem', 'nemori') for x in rows):
            lines.append(r'\midrule')
            inserted_mid = True
        ev = r['evo_types']
        lbl = r['label'].replace('_', r'\_')
        if r['key'] == 'main':
            lbl = rf'\textbf{{{lbl}}}'
        lines.append(
            f"{lbl} & {_num_pct(r['overall'])} & {_num_pct(r['plasticity'])} & "
            f"{_num_pct(r['stability'])} & {_num_pct(r['sp_f1'])} & {_num_pct(r['historical'])} & "
            f"{_num_pct(r['paired'])} & {_num_pct(r['action_f1'])} & "
            f"{_num_pct(ev.get('causal_shift'))} & {_num_pct(ev.get('gradual_drift'))} & "
            f"{_num_pct(ev.get('bounded_temporary'))} & {_num_pct(ev.get('emotional_noise'))} & "
            f"{_num_pct(ev.get('implicit_ripple'))} \\\\"
        )
        if r['key'] == 'main':
            lines.append(r'\midrule')
    lines.extend(
        [
            r'\bottomrule',
            r'\end{tabular}',
            r'\caption{Ablation study on LoCoMo Mini-Dev v3 (Qwen3-8B backbone, locked GPT-6-Luna rubric).}',
            r'\label{tab:minidev_ablation}',
            r'\end{table*}',
        ]
    )
    return '\n'.join(lines) + '\n'


def write_consolidated_reports(
    out_root: Path,
    completed_scores: Mapping[str, Mapping[str, Any]],
    *,
    main_dir: Optional[Path] = None,
    baseline_scores_path: Optional[Path] = None,
    ordered_ablations: Sequence[str] = PRIMARY_ABLATIONS,
) -> Tuple[str, str]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    if baseline_scores_path is not None:
        rows.extend(load_baseline_rows(baseline_scores_path))

    if 'main' in completed_scores:
        rows.append(_extract_row('main', completed_scores['main']))
    elif main_dir is not None and (Path(main_dir) / 'scores.json').is_file():
        main_sc = json.loads((Path(main_dir) / 'scores.json').read_text(encoding='utf-8'))
        rows.append(_extract_row('main', main_sc))

    for ab in ordered_ablations:
        if ab == 'main':
            continue
        if ab in completed_scores:
            rows.append(_extract_row(ab, completed_scores[ab]))

    md_text = format_ablation_markdown(rows)
    tex_text = format_ablation_latex(rows)
    (out_root / 'ablation_summary.md').write_text(md_text, encoding='utf-8')
    (out_root / 'ablation_table.tex').write_text(tex_text, encoding='utf-8')
    _save_json(out_root / 'ablation_summary.json', {'rows': rows})
    return md_text, tex_text


async def run_ablation_suite(
    ablations: Sequence[str],
    out_root: Path,
    *,
    main_dir: Optional[Path] = None,
    baseline_scores_path: Optional[Path] = None,
    reader_api_model: Optional[str] = None,
    judge: bool = True,
    judge_only: bool = False,
    overwrite: bool = False,
    llm_client: Optional[AsyncLLMClient] = None,
    embedder: Optional[EmbeddingEncoder] = None,
    nli_scorer: Optional[NLIScorer] = None,
    stage1_cache: Optional[Stage1CacheStore] = None,
) -> Dict[str, Dict[str, Any]]:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    base_cfg: DualAxisConfig = get_config('main')
    ds = load_and_sanitize_dataset(
        base_cfg.paths.dataset,
        expected_sha256=base_cfg.paths.expected_dataset_sha256,
        keep_sample_keys=base_cfg.stage1.keep_sample_keys,
        include_image_captions=base_cfg.stage1.include_image_captions,
    )
    rubric_path = base_cfg.paths.dataset.with_suffix('.rubric.json')

    owns_llm = llm_client is None
    shared_llm = llm_client if llm_client is not None else VLLMQwen3Client(base_cfg.llm)
    shared_embedder = embedder if embedder is not None else Qwen3EmbeddingEncoder(base_cfg.embedding)
    owns_nli = nli_scorer is None
    shared_nli = (
        nli_scorer
        if nli_scorer is not None
        else DebertaNLIClassifier(base_cfg.nli, cache_db_path=base_cfg.paths.nli_cache_db)
    )
    owns_s1 = stage1_cache is None
    shared_s1 = stage1_cache if stage1_cache is not None else Stage1CacheStore(base_cfg.paths.stage1_db)
    shared_cls = ClusterClsCacheStore(base_cfg.paths.cluster_cls_cache_db)

    completed_scores: Dict[str, Dict[str, Any]] = {}
    cache_donor_dirs: List[Path] = []
    if main_dir is not None and Path(main_dir).is_dir():
        cache_donor_dirs.append(Path(main_dir))

    try:
        for idx, ab_name in enumerate(ablations, start=1):
            ab_dir = out_root / ab_name
            scores_file = ab_dir / 'scores.json'
            if not overwrite and scores_file.is_file():
                existing = json.loads(scores_file.read_text(encoding='utf-8'))
                if existing.get('complete'):
                    print(f'=== [{idx}/{len(ablations)}] SKIP {ab_name} (already complete) ===', flush=True)
                    completed_scores[ab_name] = existing
                    cache_donor_dirs.append(ab_dir)
                    continue

            for donor in cache_donor_dirs:
                _hardlink_judge_cache(donor, ab_dir)

            cfg = get_config(ab_name)
            answers_ready = (
                not overwrite
                and (ab_dir / 'evaluation.json').is_file()
                and (ab_dir / 'action_f1.json').is_file()
                and len(list((ab_dir / 'answers').glob('*.json'))) == 48
            )

            if answers_ready:
                print(
                    f'=== [{idx}/{len(ablations)}] REUSE 48 saved answers for {ab_name} (skipping streaming QA) ===',
                    flush=True,
                )
            elif judge_only:
                print(f'=== [{idx}/{len(ablations)}] SKIP {ab_name} (--judge-only and answers incomplete) ===', flush=True)
                continue
            else:
                print(
                    f'\n================ [{idx}/{len(ablations)}] RUNNING ABLATION: {ab_name} ================',
                    flush=True,
                )
                t0 = time.perf_counter()
                reader_client: Optional[OpenRouterLLMClient] = None
                if reader_api_model:
                    reader_client = OpenRouterLLMClient(
                        reader_api_model,
                        concurrency=16,
                        cache_dir=ab_dir / 'reader_calls',
                    )
                try:
                    runner = MiniDevStreamingRunner(
                        cfg,
                        ab_dir,
                        ablation_name=ab_name,
                        llm_client=shared_llm,
                        reader_llm_client=reader_client,
                        embedder=shared_embedder,
                        nli_scorer=shared_nli,
                        stage1_cache=shared_s1,
                        cls_cache=shared_cls,
                    )
                    summary = await runner.run(dataset=ds)
                    elapsed_s = time.perf_counter() - t0
                    print(
                        f'[{ab_name}] Finished streaming QA in {elapsed_s:.1f}s '
                        f'(Action-F1={summary.action_metrics["action_f1"] * 100:.2f}%, '
                        f'LLM calls={summary.total_llm_calls})',
                        flush=True,
                    )
                finally:
                    if reader_client is not None:
                        await reader_client.aclose()

            if judge or judge_only:
                try:
                    scores = await grade_with_gpt6luna(ab_dir, cfg.paths.dataset, rubric_path)
                    completed_scores[ab_name] = scores
                    cache_donor_dirs.append(ab_dir)
                    print(format_metrics_table(scores, ablation=ab_name), flush=True)
                    md_txt, _ = write_consolidated_reports(
                        out_root,
                        completed_scores,
                        main_dir=main_dir,
                        baseline_scores_path=baseline_scores_path,
                        ordered_ablations=ablations,
                    )
                    print('\n' + md_txt, flush=True)
                except (httpx.HTTPError, RuntimeError) as exc:
                    print(
                        f'[WARN] Judge unreachable for {ab_name} ({exc}); '
                        f'48 answers are safely saved on disk! Continuing remaining GPU ablations '
                        f'(re-run with --judge-only once SSH tunnel 41227 reconnects).',
                        flush=True,
                    )
    finally:
        if owns_llm and isinstance(shared_llm, VLLMQwen3Client):
            await shared_llm.aclose()
        if owns_nli and isinstance(shared_nli, DebertaNLIClassifier):
            shared_nli.close()
        if owns_s1:
            shared_s1.close()
        shared_cls.close()

    if judge:
        write_consolidated_reports(
            out_root,
            completed_scores,
            main_dir=main_dir,
            baseline_scores_path=baseline_scores_path,
            ordered_ablations=ablations,
        )
    return completed_scores


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(description='Run all 5 core Dual-Axis v1.2 ablations on Mini-Dev v3.')
    parser.add_argument(
        '--ablations',
        nargs='+',
        choices=sorted(ABLATIONS),
        default=list(PRIMARY_ABLATIONS),
        help='Ablation variants to run (defaults to the 5 primary v1.2 ablations).',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=WORKSPACE_ROOT / 'results' / 'dual-axis-v13-ablations',
        help='Parent directory storing one subfolder per ablation + consolidated Markdown/LaTeX tables.',
    )
    parser.add_argument(
        '--main-dir',
        type=Path,
        default=WORKSPACE_ROOT / 'results' / 'dual-axis-v13-main',
        help='Frozen main run directory for table reference and judge_calls cache seeding.',
    )
    parser.add_argument(
        '--baseline-scores',
        type=Path,
        default=WORKSPACE_ROOT / 'results' / 'minidev-qwen3-v3' / 'scores.json',
        help='Optional Qwen3-8B TiMem/Nemori baseline scores.json for side-by-side table inclusion.',
    )
    parser.add_argument(
        '--reader-api-model',
        type=str,
        default=None,
        help='Optional OpenRouter reader model (defaults to local Qwen3-8B).',
    )
    parser.add_argument('--no-judge', action='store_true', help='Skip GPT-6-Luna rubric grading.')
    parser.add_argument('--judge-only', action='store_true', help='Only grade already-generated 48-QA folders.')
    parser.add_argument('--overwrite', action='store_true', help='Re-run even if scores.json is already complete.')
    args = parser.parse_args()

    completed = await run_ablation_suite(
        args.ablations,
        args.output_root,
        main_dir=args.main_dir,
        baseline_scores_path=args.baseline_scores,
        reader_api_model=args.reader_api_model,
        judge=not args.no_judge,
        judge_only=args.judge_only,
        overwrite=args.overwrite,
    )
    md_path = Path(args.output_root) / 'ablation_summary.md'
    tex_path = Path(args.output_root) / 'ablation_table.tex'
    if md_path.is_file():
        print('=================================================================')
        print(f'Saved Markdown table : {md_path}')
        print(f'Saved LaTeX table    : {tex_path}')
        print('=================================================================')
        print(md_path.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    asyncio.run(_cli_main())
