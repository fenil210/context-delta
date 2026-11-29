import json
import tempfile
import unittest
from pathlib import Path

from context_delta.corpus import Case, read_manifest, source_lines
from context_delta.revision_eval import corpus_tasks, record_scores, sha256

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

    def test_scores_require_both_versions_and_matching_prompts(self):
        case = Case("timer", "go", "timer", "What is the timer channel capacity?",
                    "direct", ("0", "1", "2", "Not specified"), "1", "0", "old text", "new text")
        tasks = corpus_tasks([case])
        guesses = {"before": "1", "after": "0", "diff_notice": "1", "no_context": "0"}
        rows = {key: {"answer": guesses[key[1]], "prompt_sha256": sha256(prompt.encode())}
                for key, (_, prompt) in tasks.items()}
        report = record_scores([case], tasks, rows)
        self.assertEqual(report["both_versions_correct"]["after"], {"n": 1, "correct": 1})
        self.assertEqual(report["both_versions_correct"]["diff_notice"], {"n": 1, "correct": 0})
        self.assertEqual(report["stale_on_changed_questions"]["diff_notice"], {"n": 1, "stale": 1})
        del rows[case.id, "no_context"]
        with self.assertRaisesRegex(ValueError, "Resume"):
            record_scores([case], tasks, rows)
        rows[case.id, "no_context"] = {"answer": "0", "prompt_sha256": "wrong"}
        with self.assertRaisesRegex(ValueError, "does not match"):
            record_scores([case], tasks, rows)
