"""Prepare report facts and rank them with a train-fitted lexical baseline."""

from collections import Counter
from dataclasses import dataclass
from math import fsum, log, sqrt
import re


@dataclass(frozen=True)
class Candidate:
    example_id: str
    split: str
    candidate_id: str
    source_type: str
    source_field: str
    source_index: int
    position: int
    text: str


def table_row_to_text(header, row):
    """Render a row using the corrected FinQA template."""
    prefix = header[0] + " " if header[0] else ""
    clauses = "".join(
        f"the {row[0]} of {heading} is {cell} ; "
        for heading, cell in zip(header[1:], row[1:])
    )
    return " ".join(part for part in (prefix + clauses).split(" ") if part).strip()


def prepare_candidates(example_id, split, pre_text, table, post_text):
    """Return report-order candidates with the upstream evidence key namespace."""
    facts = []
    for index, sentence in enumerate(pre_text):
        facts.append(Candidate(example_id, split, f"text_{index}", "text",
                               "pre_text", index, len(facts), sentence))
    for index, row in enumerate(table):
        facts.append(Candidate(example_id, split, f"table_{index}", "table",
                               "table", index, len(facts), table_row_to_text(table[0], row)))
    for index, sentence in enumerate(post_text):
        facts.append(Candidate(example_id, split, f"text_{len(pre_text) + index}", "text",
                               "post_text", index, len(facts), sentence))
    return facts


def align_evidence(candidates, supporting_facts):
    """Align by indexed key. Exact text matches are diagnostics for missing keys."""
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    aligned, issues = {}, []
    for key, annotation in supporting_facts.items():
        if key in by_id:
            aligned[key] = by_id[key].candidate_id
            continue
        matches = [
            candidate.candidate_id for candidate in candidates
            if candidate.source_type == key.split("_", 1)[0] and candidate.text == annotation
        ]
        issues.append({
            "key": key,
            "reason": "ambiguous exact text matches" if len(matches) > 1 else "no indexed candidate",
            "annotation": annotation,
            "exact_text_match_ids": matches,
        })
    return aligned, issues


class Tfidf:
    def __init__(self, pattern):
        self.token_pattern = re.compile(pattern)
        self.idf = {}
        self.document_count = 0

    def tokens(self, text):
        return self.token_pattern.findall(text.lower())

    def fit(self, texts):
        document_frequency = Counter()
        self.document_count = 0
        for text in texts:
            document_frequency.update(set(self.tokens(text)))
            self.document_count += 1
        if not document_frequency:
            raise ValueError("training candidates contain no vocabulary")
        self.idf = {
            token: log((1 + self.document_count) / (1 + count)) + 1
            for token, count in document_frequency.items()
        }

    def vector(self, text):
        weights = {
            token: count * self.idf[token]
            for token, count in Counter(self.tokens(text)).items() if token in self.idf
        }
        norm = sqrt(fsum(weight * weight for weight in weights.values()))
        return {token: weight / norm for token, weight in weights.items()}

    def rank(self, question, candidates):
        query = self.vector(question)
        scored = []
        for candidate in candidates:
            vector = self.vector(candidate.text)
            score = fsum(weight * query.get(token, 0.0) for token, weight in vector.items())
            scored.append((candidate, score))
        return sorted(scored, key=lambda item: (-item[1], item[0].position))
