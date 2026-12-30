"""Offline tests for the CUDA checker handoff. Run with python test/test_native_cuda.py."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("cuda_check", Path(__file__).resolve().parents[1] / "tools/check-native-cuda.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

DEFAULT = """path fp4 skipped, name it with --path
path matrix: passed
path dot: passed
path baseline: passed
PASSED: 0 of 438 checks failed
"""
FP4 = """  FP4 test: 4129024 products of every pair of codes and scales exact, sums within 1e-6, scale rows in order
  reference: 4-bit expert inputs decoded on the CPU (fp4-decoded), NOT the int8 reference
path fp4: passed
path matrix: passed
PASSED: 0 of 300 checks failed
"""


class NativeCudaTest(unittest.TestCase):
    def test_four_cases(self):
        self.assertEqual(list(checker.cases(True)), [
            ("cuda-small", ["--backend", "cuda", "--small"]),
            ("cuda-full", ["--backend", "cuda"]),
            ("fp4-small", ["--backend", "cuda", "--small", "--path", "fp4"]),
            ("fp4-full", ["--backend", "cuda", "--path", "fp4"]),
        ])
        self.assertEqual(len(list(checker.cases(False))), 2)

    def test_hardware_evidence(self):
        for order in ["in order", "exchanged"]:
            self.assertEqual(checker.verdict("fp4-full", 0, FP4.replace("in order", order)), "passed")
        for log in [DEFAULT, FP4.replace("4129024", "1"), FP4.replace("path fp4", "path fp4-decoded"),
                    FP4.replace("in order", "in order, EMULATED"), FP4.replace("path matrix: passed", ""),
                    FP4.replace("PASSED", "INCOMPLETE"), FP4 + "truncated\n"]:
            with self.subTest(log=log):
                self.assertNotEqual(checker.verdict("fp4-full", 0, log), "passed")
        self.assertNotEqual(checker.verdict("cuda-small", 2, DEFAULT), "passed")
        self.assertNotEqual(checker.verdict("cuda-small", 0, DEFAULT.replace("dot: passed", "dot: FAILED")), "passed")

    def test_failed_case_keeps_evidence_and_driver_fault_stops_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in [checker.CHECKER, "moenet_cpu.dll", "moenet_cuda.dll"]:
                (base / name).write_bytes(b"fixture")
            out = base / "logs"

            def fake_run(args, **kwargs):
                kwargs["stdout"].write(DEFAULT.encode() if "--small" in args else b"launch timeout\n")
                return mock.Mock(returncode=0 if "--small" in args else 2)

            with mock.patch("sys.stdout"), \
                    mock.patch("sys.argv", ["checker", tmp, str(out), "--fp4"]), \
                    mock.patch.object(checker.subprocess, "run", side_effect=fake_run), \
                    self.assertRaisesRegex(SystemExit, "driver fault"):
                checker.main()
            runs = json.loads((out / "runs.json").read_text())
            self.assertEqual([x["exit"] for x in runs], [0, 2])
            self.assertEqual(runs[0]["verdict"], "passed")
            report = (out / "checks.txt").read_text()
            self.assertIn(DEFAULT, report)
            self.assertIn("launch timeout", report)
            self.assertNotIn(tmp, report)


if __name__ == "__main__":
    unittest.main()
