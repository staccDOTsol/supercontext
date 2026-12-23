import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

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


if __name__ == "__main__":
    unittest.main()
