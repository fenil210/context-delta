"""Materialize annotated excerpts from checksum-pinned release sources."""

import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

ARMS = ("before", "after", "diff_notice", "no_context")
LETTERS = "ABCD"
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
SOURCE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")
RAW_PATH = re.compile(r"https://raw\.githubusercontent\.com/([\w.-]+/[\w.-]+)/([0-9a-f]{40})/[\w./-]+")
MAX_SOURCE_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class Case:
    id: str
    project: str
    family: str
    question: str
    evidence_kind: str
    choices: tuple[str, ...]
    old_gold: str
    new_gold: str
    before: str
    after: str

    def prompts(self):
        patch = "\n".join(difflib.unified_diff(
            self.before.splitlines(), self.after.splitlines(), "old", "new", n=1, lineterm="",
        ))
        options = "\n".join(f"{a}. {b}" for a, b in zip(LETTERS, self.choices))
        instruction = ("Answer from the current reference text when supplied. A change note replaces lines "
                       "marked minus with lines marked plus. Reply with one option letter.")
        material = (self.before, self.after, f"{self.before}\n\nChange note:\n{patch or 'No change.'}", "")
        for arm, document in zip(ARMS, material):
            yield arm, f"{instruction}\n\n{document}\n\n{self.question}\n{options}"


def read_manifest(path):
    raw = json.loads(path.read_text())
    if raw["schema_version"] != 1 or raw["split"] != "development":
        raise ValueError("Expected a version 1 development manifest.")
    repositories = {}
    for name, source in raw["sources"].items():
        url = RAW_PATH.fullmatch(source["url"])
        if not (SOURCE_ID.fullmatch(name) and url and HEX40.fullmatch(source["commit"])
                and url[2] == source["commit"] and ".." not in source["url"].split("/")
                and HEX64.fullmatch(source["sha256"]) and source["license"]):
            raise ValueError(f"Invalid source pin: {name}")
        repositories[name] = url[1]
    groups = {}
    for case in raw["cases"]:
        project = case["project"]
        files = [{span["file"] for span in case[arm]} for arm in ("before", "after")]
        repos = {repositories[file] for snapshot in files for file in snapshot}
        pair = tuple({raw["sources"][file]["commit"] for file in snapshot} for snapshot in files)
        if (len(repos) != 1 or next(iter(repos)).rsplit("/", 1)[-1] != project
                or any(len(commits) != 1 for commits in pair) or pair[0] == pair[1]):
            raise ValueError(f"Evidence is not a consistent revision pair: {case['id']}")
        group = project, case["family"]
        if groups.setdefault(group, pair) != pair:
            raise ValueError(f"Conflicting revision pair in group: {group}")
    return raw


def source_lines(directory, name, source, *, download):
    path = directory / name
    exists = path.is_file()
    if exists:
        data = path.read_bytes()
    elif download:
        with urlopen(source["url"], timeout=30) as response:
            data = response.read(MAX_SOURCE_BYTES + 1)
    else:
        raise FileNotFoundError(f"Missing {path}; run the fetch command first.")
    if len(data) > MAX_SOURCE_BYTES or hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"Source checksum mismatch: {name}")
    decoded = data.decode("utf-8")
    if not exists:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return decoded.splitlines()


def render_document(spans, sources):
    passages = []
    for span in spans:
        name = span["file"]
        lines = sources[name]
        chunks = []
        for start, end in span["lines"]:
            if not 1 <= start <= end <= len(lines):
                raise ValueError(f"Invalid line span for {name}: {start}-{end}")
            chunks.append("\n".join(lines[start - 1:end]).strip())
        if not chunks or any(not chunk for chunk in chunks):
            raise ValueError(f"Empty evidence excerpt: {name}")
        passages.append("\n\n".join(chunks))
    if not passages:
        raise ValueError("Document has no evidence passages.")
    return "\n\n".join(f"Passage {i}\n{body}" for i, body in enumerate(passages, 1))


def load_cases(manifest, sources_dir, *, download=False):
    raw = read_manifest(manifest)
    sources = {name: source_lines(sources_dir, name, pin, download=download)
               for name, pin in raw["sources"].items()}
    cases, seen = [], set()
    for entry in raw["cases"]:
        case = Case(**{**entry, "choices": tuple(entry["choices"]),
                      "before": render_document(entry["before"], sources),
                      "after": render_document(entry["after"], sources)})
        if (case.id in seen or len(case.choices) != 4 or len(set(case.choices)) != 4
                or not {case.old_gold, case.new_gold}.issubset(case.choices)
                or case.evidence_kind not in {"direct", "cross-section", "unchanged"}
                or (case.evidence_kind == "unchanged") != (case.old_gold == case.new_gold)
                or case.before == case.after):
            raise ValueError(f"Invalid revision case: {case.id}")
        cases.append(case)
        seen.add(case.id)
    if not cases:
        raise ValueError("Manifest has no revision cases.")
    return cases
