import json
import tempfile
import unittest
from pathlib import Path

from context_delta.cases import UNLISTED, make_cases
from context_delta.prefix import common_prefix_length
from context_delta.run import initialize_run, read_trials, record_line, summarize


class CasesTest(unittest.TestCase):
    def test_edits_and_controls(self):
        cases = make_cases(seed=23, per_family=4, filler_records=5)
        self.assertEqual(cases, make_cases(seed=23, per_family=4, filler_records=5))
        self.assertEqual(len({case.case_id for case in cases}), 16)
        for case in cases:
            with self.subTest(case=case.case_id):
                self.assertEqual(len(set(case.choices)), 3)
                self.assertIn(case.before, case.choices)
                self.assertIn(case.after, case.choices)
                self.assertIn(f" is {case.before}.", case.original)
                self.assertNotIn("Revision notice:", case.prompt("updated"))
                self.assertIn(case.correction, case.prompt("correction"))
                if case.family == "delete":
                    self.assertEqual(case.after, UNLISTED)
                    self.assertNotIn("R1:", case.updated)
                elif case.family == "unrelated":
                    self.assertEqual(case.before, case.after)
                    self.assertEqual(case.original.splitlines()[1], case.updated.splitlines()[1])
                else:
                    self.assertIn(f" is {case.after}.", case.updated)
                    self.assertNotEqual(case.before, case.after)


class PrefixTest(unittest.TestCase):
    def test_reuse_stops_at_the_first_changed_token(self):
        self.assertEqual(common_prefix_length([1, 2, 3, 4], [1, 9, 3, 4]), 1)
        self.assertEqual(common_prefix_length([1, 2, 3], [1, 2]), 2)
        self.assertEqual(common_prefix_length([1], [9]), 0)


class RunTest(unittest.TestCase):
    def test_resume_keeps_prior_rows_and_rejects_mixed_or_duplicate_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            trials = initialize_run(path, {"seed": 11})
            row = {"case_id": "direct-000", "arm": "updated"}
            trials.write_text(record_line(row))
            expected = {("direct-000", "updated"), ("direct-000", "correction")}
            self.assertEqual(read_trials(initialize_run(path, {"seed": 11}), expected), {
                ("direct-000", "updated"): row,
            })
            with self.assertRaisesRegex(ValueError, "different manifest"):
                initialize_run(path, {"seed": 12})
            trials.write_text(record_line(row) * 2)
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                read_trials(trials, expected)
            self.assertEqual(json.loads((path / "manifest.json").read_text()), {"seed": 11})

    def test_summary_counts_paired_failures(self):
        common = dict(case_id="reference-000", family="reference", prompt_tokens=600, forward_ms=100)
        trials = {
            (common["case_id"], "updated"): dict(common, arm="updated", correct=True, stale=False),
            (common["case_id"], "correction"): dict(common, arm="correction", correct=False, stale=True),
        }
        result = summarize(trials)
        self.assertEqual(result["all"]["paired"], {"n": 1, "updated_only": 1, "correction_only": 0})
        self.assertEqual(result["reference"]["correction"]["stale"], 1)


if __name__ == "__main__":
    unittest.main()
