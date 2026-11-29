import json
import tempfile
import unittest
from pathlib import Path

from context_delta.corpus import Case, read_manifest, source_lines
from context_delta.revision_eval import corpus_tasks, record_scores, sha256, validate_trials
from context_delta.run import read_trials

DATASET = Path(__file__).resolve().parents[1] / "datasets/dev/release-revisions.json"


class RevisionBenchmarkTest(unittest.TestCase):
    def test_corrupted_source_and_mismatched_commit_are_rejected(self):
        raw = read_manifest(DATASET)
        name, pin = next(iter(raw["sources"].items()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / name).write_text("corrupted cache")
            with self.assertRaisesRegex(ValueError, "checksum"):
                source_lines(path, name, pin, download=False)
            raw["sources"][name]["commit"] = "0" * 40
            manifest = path / "invalid.json"
            manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "source pin"):
                read_manifest(manifest)
            raw = read_manifest(DATASET)
            raw["cases"][0]["before"][0]["file"] = "go-1.22.12-sleep.go"
            manifest.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "consistent revision pair"):
                read_manifest(manifest)

    def test_scores_require_both_versions_and_matching_prompts(self):
        case = Case("timer", "go", "timer", "What is the timer channel capacity?",
                    "direct", ("0", "1", "2", "Not specified"), "1", "0", "old text", "new text")
        tasks = corpus_tasks([case])
        guesses = {"before": "1", "after": "0", "diff_notice": "1", "no_context": "0"}
        rows = {
            key: {"answer": guesses[key[1]], "prompt_sha256": sha256(prompt.encode()),
                  "run_sha256": "run-a", "choice_logits": [float(choice == guesses[key[1]]) for choice in case.choices]}
            for key, (_, prompt) in tasks.items()
        }
        report = record_scores([case], tasks, rows, "run-a")
        self.assertEqual(report["both_versions_correct"]["after"], {"n": 1, "correct": 1})
        self.assertEqual(report["both_versions_correct"]["diff_notice"], {"n": 1, "correct": 0})
        self.assertEqual(report["stale_on_changed_questions"]["diff_notice"], {"n": 1, "stale": 1})

        key = case.id, "after"
        for mutation in ({"answer": "1"}, {"prompt_sha256": "wrong"}, {"run_sha256": "run-b"},
                         {"choice_logits": [float("nan"), 0.0, 0.0, 0.0]}):
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "does not match"):
                validate_trials(tasks, {key: {**rows[key], **mutation}}, "run-a")
        del rows[case.id, "no_context"]
        with self.assertRaisesRegex(ValueError, "Resume"):
            record_scores([case], tasks, rows, "run-a")

    def test_unterminated_trial_is_rejected_before_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trials.jsonl"
            path.write_text(json.dumps({"case_id": "1", "arm": "before"}))
            with self.assertRaisesRegex(ValueError, "Unterminated trial"):
                read_trials(path, {("1", "before")})
