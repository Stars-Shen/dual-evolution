"""Smoke test the frozen data reader and verify the native metric labels directly."""
from common import OUT, ROOT, SOURCE, guard, read, save, sha, turns


def check_external(path, samples):
    import ast
    import __future__
    from datetime import datetime
    from pathlib import Path
    import runpy
    import tempfile
    import shutil

    ext = SOURCE.parents[2]
    expected = {s["sample_id"]: len(turns(s)) for s in samples}
    amem = runpy.run_path(str(ext / "AgenticMemory/load_dataset.py"))
    rows = amem["load_locomo_dataset"](path)
    assert len(rows) == len(samples)
    for sample, row in zip(samples, rows, strict=True):
        assert (
            sum(len(s.turns) for s in row.conversation.sessions.values())
            == expected[sample["sample_id"]]
        )
    # Load just the original two Nemori parsing functions, avoiding the memory server import.
    file = ext / "nemori/evaluation/locomo/add.py"
    functions = [
        n
        for n in ast.parse(file.read_bytes()).body
        if isinstance(n, ast.FunctionDef) and n.name in ("parse_timestamp", "build_messages")
    ]
    ns = {"datetime": datetime}
    exec(
        compile(
            ast.Module(functions, []), str(file), "exec", flags=__future__.annotations.compiler_flag
        ),
        ns,
    )
    assert {
        s["sample_id"]: len(ns["build_messages"](s["conversation"])) for s in samples
    } == expected
    with tempfile.TemporaryDirectory() as td:
        # The original splitter also writes relative to its own module path.
        module = Path(td) / "experiments/dataset_utils/locomo/locomo_parser.py"
        module.parent.mkdir(parents=True)
        (Path(td) / "experiments/data").mkdir()
        shutil.copyfile(ext / "TiMem/experiments/dataset_utils/locomo/locomo_parser.py", module)
        parser = runpy.run_path(str(module))["LocomoParser"]
        assert parser(td).split_dataset_from_json(str(path), td)
        files = list(Path(td).glob("locomo10_timem_*_session_*.json"))
        for sid, total in expected.items():
            assert (
                sum(read(f)["total_turns"] for f in files if f"_{sid}_session_" in f.name) == total
            )
    print(
        "A-MEM, Nemori and TiMem input parsers read",
        sum(expected.values()),
        "turns each across",
        len(expected),
        "conversations.",
    )


def check(path=None, rubric=None):
    import sys

    sys.path.insert(0, str(ROOT))
    from dual_axis_mem.stage1_preprocess import load_and_sanitize_dataset
    from dual_axis_mem.run_minidev_v3 import load_evaluation_questions, METRIC_SUBTYPES

    guard()
    path = path or OUT / "pilot.json"
    dataset = read(path)
    book = read(rubric or OUT / "rubrics_v1.json")
    assert sha(path) == book["dataset_sha256"]
    ds = load_and_sanitize_dataset(path, expected_sha256=book["dataset_sha256"])
    check_external(path, dataset)
    questions, cases = load_evaluation_questions(path, ds.dia_id_mappings)
    assert len(questions) == len(book["items"]) and len(cases) == sum(
        len(s["evolution_qa"]) for s in dataset
    )
    for question in questions:
        assert any(question["sub_type"] in labels for labels in METRIC_SUBTYPES.values())
    for conv in dataset:
        mapping = ds.dia_id_mappings[conv["sample_id"]]
        forward, inverse = mapping["original_to_runtime"], mapping["runtime_to_original"]
        assert set(forward) == set(turns(conv))
        assert all(inverse[v] == k for k, v in forward.items())
    guard()
    print(
        f"Frozen reader loaded {len(questions)} questions and {len(cases)} cases. All legacy metric labels covered."
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--rubric", type=Path)
    args = p.parse_args()
    check(args.dataset, args.rubric)
