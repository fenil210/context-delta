import re
import unittest
from collections import Counter

from context_delta.qualify import cases


class QualificationCasesTest(unittest.TestCase):
    def test_gold_answers_follow_the_records_in_each_layout(self):
        examples = list(cases())
        self.assertEqual(len({(row["case_id"], row["arm"]) for row in examples}), 48)
        for row in examples:
            with self.subTest(case=row["case_id"], layout=row["arm"]):
                prompt = row["prompt"]
                fees = dict(re.findall(r"([A-Z][a-z]+)(?: plan)? costs (\d+) credits", prompt))
                if row["arm"] == "direct":
                    target = re.search(r"How much does the (\w+) plan cost", prompt)[1]
                else:
                    shop = re.search(r"How much does the (\w+) shop", prompt)[1]
                    target = re.search(rf"The {shop} shop uses plan (\w+)", prompt)[1]
                options = dict(re.findall(r"^([ABCD])\. (\d+) credits$", prompt, re.MULTILINE))
                self.assertEqual(options[row["gold"]], fees[target])
        for layout in ("direct", "adjacent", "distant"):
            self.assertEqual(Counter(row["gold"] for row in examples if row["arm"] == layout),
                             Counter(dict.fromkeys("ABCD", 4)))
