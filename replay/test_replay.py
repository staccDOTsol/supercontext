import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

import bench
import gates
import parity
import qa
from sources import digest


class ReplayTests(unittest.TestCase):
    def test_equal_nonzero_and_empty_are_failures(self):
        for rc, size in ((0, 0), (2, 100), (2, 0), (0, parity.CAP)):
            row = {"exit": rc, "bytes": size, "sha256": "same"}
            self.assertFalse(parity.match(row, row))
        self.assertFalse(parity.match({"exit": None}, {"exit": None}))

    def test_frame_validation(self):
        styled = b"\x1b[31mred\x1b[0m"
        block = len(styled).to_bytes(8, "little") + styled
        self.assertEqual(gates.frame_stats(block * 2)["distinct_frames"], 1)
        with self.assertRaises(ValueError):
            gates.frame_stats(block[:-1])
        reset = b"\x1b[0m"
        result = gates.frame_stats(len(reset).to_bytes(8, "little") + reset)
        self.assertEqual((result["styled_frames"], result["printable_frames"]), (0, 0))

    def test_fixed_retention(self):
        paths = ["other"] * 7 + ["gold"]
        docs = ["x" * 600] * 7 + ["answer"]
        result = bench.measure(list(range(8)), docs, paths, ("gold", "answer"))
        self.assertTrue(result["file_at_8"])
        self.assertFalse(result["iterator_in_budget"])
        self.assertEqual(result["retained_sha256"], digest(b"x" * 2048))
        with self.assertRaises(ValueError):
            bench.measure([0] * 8, docs, paths, ("gold", "answer"))
        with self.assertRaises(ValueError):
            bench.measure(list(range(8)), ["x"] * 8, paths, ("gold", "answer"))

    def test_task_provenance(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tasks.json"
            path.write_text(json.dumps({f"Q{i:02}": {"question": str(i)} for i in range(1, 11)}))
            expected = digest(path.read_bytes())
            self.assertEqual(qa.read_tasks(path, expected)["Q01"], "1")
            path.write_text("{}")
            with self.assertRaises(ValueError):
                qa.read_tasks(path, expected)

    def test_task_duplicates_and_single_read(self):
        rows = [{"id": f"Q{i:02}", "question": str(i)} for i in range(1, 11)]
        source = Mock()
        data = json.dumps({"tasks": rows}).encode()
        source.read_bytes.return_value = data
        self.assertEqual(qa.read_tasks(source, digest(data))["Q10"], "10")
        source.read_bytes.assert_called_once_with()
        for payload in (json.dumps(rows + [rows[0]]).encode(), b'{"Q01":1,"Q01":2}'):
            source.read_bytes.return_value = payload
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                qa.read_tasks(source, digest(payload))

    def test_conditional_query_contract(self):
        # Unit test only. This does not import or measure an upstream engine.
        engine = Mock()
        engine.rank.return_value = [(2, 3.0), (1, 2.0), (0, 1.0)]
        engine.scores.return_value = np.array([1.0, 2.0, 3.0])
        task = {"task_id": "Q01", "all_gold_in_top3": False,
                "top3": [{"chunk_index": i, "score": v} for i, v in engine.rank.return_value]}
        history = {"tasks": [task]}
        q = {"Q01": "test input only"}
        row = qa.query_run(engine, q, history)["Q01"]
        self.assertFalse(row["archived_all_gold_in_top3"])
        self.assertNotIn("all_gold_in_top3", row)
        self.assertNotIn(q["Q01"], json.dumps(row))
        self.assertEqual(len(row["rank_ns"]), 15)
        self.assertEqual(engine.rank.call_count, 15)
        for call in engine.rank.call_args_list:
            self.assertEqual(call.args, (q["Q01"],))
            self.assertEqual(call.kwargs, {"top": 3, "expand": False})
        engine.rank.side_effect = [engine.rank.return_value] * 14 + [[(2, 4.0), (1, 2.0), (0, 1.0)]]
        with self.assertRaisesRegex(ValueError, "result drift"):
            qa.query_run(engine, q, history)


if __name__ == "__main__":
    unittest.main()
