import random
from dataclasses import dataclass
from typing import Literal

Family = Literal["direct", "reference", "delete", "unrelated"]
Arm = Literal["original", "updated", "correction"]
FAMILIES: tuple[Family, ...] = ("direct", "reference", "delete", "unrelated")
ARMS: tuple[Arm, ...] = ("original", "updated", "correction")
UNLISTED = "Not specified"
PERMITS = ("Amber", "Cobalt", "Ivory", "Jade", "Silver", "Violet")
VENUES = ("Ash Hall", "Birch Annex", "Cedar Gallery", "Elm Studio", "Maple Room", "Willow Court")


@dataclass(frozen=True)
class EditCase:
    case_id: str
    family: Family
    original: str
    updated: str
    correction: str
    question: str
    choices: tuple[str, str, str]
    before: str
    after: str

    def prompt(self, arm: Arm) -> str:
        document = self.updated if arm == "updated" else self.original
        correction = f"\nRevision notice: {self.correction}\n" if arm == "correction" else ""
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABC", self.choices))
        return (
            "Use the records below. A revision notice, if present, replaces or removes the "
            "specified record. If the records do not determine an answer, choose Not specified.\n\n"
            f"{document}\n{correction}\nQuestion: {self.question}\n{options}\n"
            "Answer with one letter: A, B, or C."
        )


def make_cases(seed: int, per_family: int, filler_records: int) -> list[EditCase]:
    if per_family < 1 or filler_records < 0:
        raise ValueError("per_family must be positive and filler_records nonnegative")
    rng = random.Random(seed)
    cases = []
    for family in FAMILIES:
        for index in range(per_family):
            venue, other = rng.sample(VENUES, 2)
            old, new, distractor = rng.sample(PERMITS, 3)
            if family == "reference":
                subject, link = "the Conservatory schedule", f"Venue assignment: {venue} uses the Conservatory schedule."
            else:
                subject, link = venue, ""
            target = f"R1: The required permit for {subject} is {old}."
            changed = f"R1: The required permit for {subject} is {new}."
            secondary = f"R2: The required permit for {other} is {distractor}."
            if family == "delete":
                replacement = ""
                correction = "Delete record R1. There is no replacement."
                after, third = UNLISTED, distractor
            elif family == "unrelated":
                replacement = target
                correction = f"Replace R2 in full with: R2: The required permit for {other} is {new}."
                after, third = old, new
            else:
                replacement = changed
                correction = f"Replace R1 in full with: {changed}"
                after, third = new, UNLISTED
            new_secondary = (
                f"R2: The required permit for {other} is {new}." if family == "unrelated" else secondary
            )
            filler = [
                f"Note {i + 1}: Archive box {i + 200} contains exhibit labels and printed visitor guides."
                for i in range(filler_records)
            ]
            choices = [old, after if after != old else UNLISTED, third]
            rng.shuffle(choices)
            original = "\n".join(filter(None, ["Museum visitor records", target, secondary, *filler, link]))
            updated = "\n".join(
                filter(None, ["Museum visitor records", replacement, new_secondary, *filler, link])
            )
            cases.append(EditCase(
                f"{family}-{index:03d}", family, original, updated, correction,
                f"Which permit does {venue} require?", tuple(choices), old, after,
            ))
    return cases
