import copy
from datetime import date
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import qc_pipeline as qc
from common import read


class RuleTests(unittest.TestCase):
    def setUp(self):
        q = "Where does Avery hold game night?"
        self.case = {
            "qa_pairs": [{"question": q, "answer": "hall"}, {"question": q, "answer": "home"}],
            "window_start": "2023-04-02",
            "window_end": "2023-04-08",
        }
        self.dates = [date(2023, 4, 8), date(2023, 4, 9)]

    def test_edges(self):
        qc.window_check(self.case, self.dates)
        with self.assertRaises(ValueError):
            qc.window_check(self.case, [date(2023, 4, 1), self.dates[1]])
        with self.assertRaises(ValueError):
            qc.window_check(self.case, [self.dates[0], self.dates[0]])

    def test_pair_equality_and_spoilers(self):
        for text in (
            "Where now?",
            "Where during repairs?",
            "Where now that work is over?",
            "Where now? Where previously?",
        ):
            c = copy.deepcopy(self.case)
            c["qa_pairs"][1]["question"] = text
            if text != "Where now?":
                c["qa_pairs"][0]["question"] = text
            with self.assertRaises(ValueError):
                qc.window_check(c, self.dates)

    def test_template_is_empty_and_checkpointed(self):
        for method in ("timem", "nemori"):
            body = qc.empty_request(method, "Where does Avery meet?", "2 April, 2023")
            text = body["messages"][0]["content"]
            self.assertIn("Current checkpoint: 2 April, 2023", text)
            self.assertEqual(text.count("Where does Avery meet?"), 1)
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertNotIn("{question}", text)

    def test_evidence_and_lifecycle(self):
        s = {
            "conversation": {
                "speaker_a": "A",
                "speaker_b": "B",
                "session_1": [{"dia_id": "D1:1", "speaker": "A", "text": "I sketch profiles."}],
                "session_2": [
                    {"dia_id": "D2:1", "speaker": "B", "text": "Busy day?"},
                    {"dia_id": "D2:1_inj_1", "speaker": "A", "text": "Ugh, portraits!"},
                ],
                "session_3": [],
            }
        }
        case = {
            "evo_id": "c",
            "evo_type": "emotional_noise",
            "gold_action": "STAGED",
            "topic_slot": "art",
            "target_speaker": "A",
            "core_entities": ["portraits"],
            "baseline_evidence": ["D1:1"],
            "trigger_evidence": ["D2:1_inj_1"],
            "source_type": "synthetic",
            "stage_evidence": [
                {"session": "session_2", "after": "D2:1", "evidence": ["D2:1_inj_1"]}
            ],
            "qa_pairs": [
                {
                    "sub_type": "baseline_preserved",
                    "diagnostic_subtype": "noise_stability",
                    "expected_action": "STAGED",
                    "query_after_session": "session_3",
                    "question": "What does A sketch?",
                    "answer": "Profiles.",
                }
            ],
        }
        self.assertEqual(qc.checked(s, case), [])
        for field, value in [
            ("trigger_evidence", ["D9:1"]),
            ("baseline_evidence", []),
            ("gold_action", "REVISE"),
        ]:
            self.assertTrue(qc.checked(s, dict(case, **{field: value})))
        case["qa_pairs"][0]["query_after_session"] = "session_2"
        self.assertTrue(qc.checked(s, case))

    def test_rubric_hash_changes(self):
        from common import save, sha

        with TemporaryDirectory() as td:
            p = Path(td) / "pilot.json"
            save(p, [{"evolution_qa": [{"evo_id": "x", "qa_pairs": [{}]}]}])
            book = qc.rubric_lock(p, {"x.0": {"required": "blue", "forbidden": "green"}})
            self.assertEqual(book["dataset_sha256"], sha(p))
            with self.assertRaises(ValueError):
                qc.rubric_lock(p, {})


class PilotSafetyTests(unittest.TestCase):
    def test_anchor_ids_and_missing_questions(self):
        from generate import compile_sample
        from common import HERE, inventory, turns

        source = inventory()
        seed = read(HERE / "briefs" / "conv-44-edits.json")
        d = seed["8"]
        plan = dict(type=d["evo_type"])
        with self.assertRaisesRegex(
            ValueError, r"implicit_ripple requires 1 questions.*received 0"
        ):
            compile_sample(source, [plan], [dict(d, questions=[])])
        sample, _ = compile_sample(source, [plan, plan], [d, d])
        anchor = d["stages"][0]["after"]
        expected = [f"{anchor}_inj_{i}" for i in range(1, 5)]
        rows = list(turns(sample))
        self.assertEqual(rows[rows.index(anchor) + 1 : rows.index(anchor) + 5], expected)
        self.assertEqual(sample["evolution_qa"][1]["baseline_evidence"], expected[2:])

    def test_actual_sessions_exclude_dangling_dates(self):
        from common import sessions

        self.assertEqual(
            sessions(
                {
                    "conversation": {
                        "session_1": [],
                        "session_1_date_time": "x",
                        "session_9_date_time": "y",
                    }
                }
            ),
            [1],
        )

    def test_blind_packet_balanced_and_no_evidence_markers(self):
        from packets import export
        from common import TYPES

        conv = {"speaker_a": "A", "speaker_b": "B"}
        cases = []
        for i, typ in enumerate(TYPES, 1):
            for j in (1, 2):
                n = 2 * i + j
                org = f"D{n}:1"
                inj = f"D{n}:2_inj_1"
                session = f"session_{n}"
                conv[session] = [
                    {"dia_id": org, "speaker": "A", "text": "Has anyone seen my book?"},
                    {"dia_id": inj, "speaker": "A", "text": "I found it here."},
                ]
                conv[session + "_date_time"] = "today"
                cases.append(
                    {
                        "evo_id": f"{typ}{j}",
                        "evo_type": typ,
                        "baseline_evidence": [org],
                        "trigger_evidence": [inj],
                        "stage_evidence": [{"evidence": [inj]}],
                        "gold_action": "TEST",
                        "qa_pairs": [
                            {
                                "query_after_session": session,
                                "question": "Where?",
                                "answer": "Here.",
                            }
                        ],
                    }
                )
        s = {"sample_id": "fixture", "conversation": conv, "evolution_qa": cases}
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            export([s], folder, n=10)
            txt = (folder / "naturalness_blind_10.jsonl").read_text()
            self.assertEqual(len(txt.splitlines()), 10)
            self.assertNotIn("_inj_", txt)
            self.assertNotIn("dia_id", txt)
            labels = list(read(folder / "private_keys.json")["naturalness"].values())
            self.assertEqual(labels.count("original"), labels.count("injected"))
            with self.assertRaises(ValueError):
                export([s], folder, n=50)
