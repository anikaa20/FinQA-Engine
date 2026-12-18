"""Read and validate the labeled FinQA splits without changing their records."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .phase1 import COUNTS, EXAMPLE_ID


EVIDENCE_ID = re.compile(r"(text|table)_(-?\d+)")


@dataclass(frozen=True)
class Example:
    split: str
    record: dict

    @property
    def id(self):
        return self.record["id"]

    @property
    def report_page(self):
        return self.id.rsplit("-", 1)[0]

    @property
    def pre_text(self):
        return self.record["pre_text"]

    @property
    def post_text(self):
        return self.record["post_text"]

    @property
    def table(self):
        return self.record["table"]

    @property
    def question(self):
        return self.record["qa"]["question"]

    @property
    def supporting_facts(self):
        return self.record["qa"]["gold_inds"]

    @property
    def program(self):
        return self.record["qa"]["program"]

    @property
    def reference_answer(self):
        return self.record["qa"]["exe_ans"]

    def evidence_issues(self):
        """Report invalid locations without resolving negative indices."""
        text = self.pre_text + self.post_text
        for key, annotation in self.supporting_facts.items():
            source, index = EVIDENCE_ID.fullmatch(key).groups()
            size = len(text) if source == "text" else len(self.table)
            if not 0 <= int(index) < size:
                yield {
                    "id": self.id,
                    "evidence_key": key,
                    "issue": "negative index" if int(index) < 0 else "out of range",
                    "matching_text_indices": (
                        [i for i, sentence in enumerate(text) if sentence == annotation]
                        if source == "text" else []
                    ),
                    "status": "unresolved",
                }


@dataclass(frozen=True)
class Split:
    examples: dict[str, Example]
    sha256: str


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return obj


def invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate(record, location):
    if not isinstance(record, dict):
        raise ValueError(f"{location}: expected an example object")
    identifier = record.get("id")
    if not isinstance(identifier, str) or not EXAMPLE_ID.fullmatch(identifier):
        raise ValueError(f"{location}: missing or invalid id {identifier!r}")
    location = f"{location} ({identifier})"
    for field in ("pre_text", "post_text"):
        if not string_list(record.get(field)):
            raise ValueError(f"{location}: {field} must be a list of strings")
    table = record.get("table")
    if (not isinstance(table, list) or not table
            or not all(string_list(row) and row for row in table)
            or len({len(row) for row in table}) != 1):
        raise ValueError(f"{location}: table must be a nonempty rectangular array of strings")
    qa = record.get("qa")
    if not isinstance(qa, dict):
        raise ValueError(f"{location}: qa must be an object")
    for field in ("question", "program", "program_re"):
        value = qa.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{location}: qa.{field} must be a nonempty string")
    if type(qa.get("exe_ans")) not in (int, float, str):
        raise ValueError(f"{location}: qa.exe_ans must be a number or string")
    facts = qa.get("gold_inds")
    if not isinstance(facts, dict) or not facts:
        raise ValueError(f"{location}: qa.gold_inds must be a nonempty object")
    for key, value in facts.items():
        if not EVIDENCE_ID.fullmatch(key) or not isinstance(value, str):
            raise ValueError(f"{location}: invalid evidence key or value for {key!r}")


def load_split(split: str, directory: Path = Path("data/official")) -> Split:
    if split not in COUNTS:
        raise ValueError(f"unknown split {split!r}; expected {', '.join(COUNTS)}")
    path = directory / f"{split}.json"
    raw = path.read_bytes()
    try:
        records = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                             parse_constant=invalid_constant)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON array")
    examples = {}
    for index, record in enumerate(records):
        location = f"{path}[{index}]"
        validate(record, location)
        example = Example(split, record)
        if example.id in examples:
            raise ValueError(f"{location}: duplicate ID {example.id}")
        examples[example.id] = example
    return Split(examples, sha256(raw).hexdigest())
