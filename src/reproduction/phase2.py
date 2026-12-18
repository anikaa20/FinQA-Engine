"""Inspect FinQA examples and generate training-set dataset statistics."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median

from .dataset import load_split
from .phase1 import COUNTS, OFFICIAL_COMMIT


STEP = re.compile(r"(?:^|\),\s*)([a-z][a-z_-]*)\(")
REFERENCE = re.compile(r"#\d+")


def inspect(example):
    print(f"{example.id} ({example.split})")
    print(f"Question: {example.question}")
    print(f"Program: {example.program}")
    print(f"Reference execution answer: {example.reference_answer}")
    print("\nText before table")
    for index, sentence in enumerate(example.pre_text):
        print(f"  text_{index} [pre_text[{index}]]  {sentence}")
    print("\nTable rows (row 0 is the header)")
    for index, row in enumerate(example.table):
        print(f"  table_{index}  {' | '.join(row)}")
    print("\nText after table")
    for index, sentence in enumerate(example.post_text):
        print(f"  text_{len(example.pre_text) + index} [post_text[{index}]]  {sentence}")
    print("\nAnnotated evidence")
    for key, annotation in example.supporting_facts.items():
        print(f"  {key}  {annotation}")
    for issue in example.evidence_issues():
        print(f"  {issue['evidence_key']} unresolved ({issue['issue']}). "
              f"Exact text matches: {issue['matching_text_indices']}")


def distribution(values):
    return {
        "min": min(values), "median": median(values), "mean": round(mean(values), 3),
        "max": max(values), "histogram": dict(sorted(Counter(values).items())),
    }


def training_statistics(examples):
    lengths, fact_counts, step_counts, multistep = [], [], [], []
    operations, references, reference_examples, sources = (
        Counter(), Counter(), Counter(), Counter()
    )
    any_reference = 0
    for example in examples:
        lengths.append(len(example.question.split()))
        fact_counts.append(len(example.supporting_facts))
        categories = {key.split("_", 1)[0] for key in example.supporting_facts}
        sources.update(["both" if len(categories) == 2 else categories.pop()])
        steps = STEP.findall(example.program)
        if not steps:
            raise ValueError(f"{example.id}: no operation boundaries found in qa.program")
        step_counts.append(len(steps))
        operations.update(steps)
        ref_tokens = REFERENCE.findall(example.program)
        references.update(ref_tokens)
        reference_examples.update(set(ref_tokens))
        any_reference += bool(ref_tokens)
        if len(steps) > 1:
            multistep.append((len(steps), example))
    multistep.sort(key=lambda entry: (-entry[0], entry[1].id))
    return {
        "question_whitespace_tokens": distribution(lengths),
        "annotated_supporting_facts": distribution(fact_counts),
        "program_steps": distribution(step_counts),
        "operation_occurrences": dict(operations.most_common()),
        "evidence_sources_by_annotation_key": dict(sources.most_common()),
        "step_reference_occurrences": dict(sorted(references.items())),
        "examples_per_step_reference": dict(sorted(reference_examples.items())),
        "examples_with_step_reference": any_reference,
        "multistep_count": len(multistep),
        "multistep_examples": [
            {"id": example.id, "steps": count, "question": example.question,
             "program": example.program, "reference_answer": example.reference_answer}
            for count, example in multistep[:3]
        ],
    }


def analyze(directory):
    integrity, ids, pages = {}, {}, {}
    for split, expected in COUNTS.items():
        data = load_split(split, directory)
        ids[split] = set(data.examples)
        pages[split] = {example.report_page for example in data.examples.values()}
        integrity[split] = {
            "examples": len(data.examples), "expected_examples": expected,
            "count_matches": len(data.examples) == expected,
            "distinct_report_pages": len(pages[split]), "observed_sha256": data.sha256,
            "evidence_index_issues": [
                issue for example in data.examples.values() for issue in example.evidence_issues()
            ],
        }
        if split == "train":
            statistics = training_statistics(data.examples.values())
    return {
        "expected_upstream_commit": OFFICIAL_COMMIT,
        "pinned_commit_provenance": "unverified",
        "legacy_environment": "unverified",
        "official_program_execution": "pending verification",
        "splits": integrity,
        "split_overlap": {
            f"{left}/{right}": {
                "example_ids": sorted(ids[left] & ids[right]),
                "report_pages": sorted(pages[left] & pages[right]),
            }
            for left, right in combinations(COUNTS, 2)
        },
        "training_statistics": statistics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/official"))
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = commands.add_parser("inspect")
    inspect_parser.add_argument("id")
    inspect_parser.add_argument("--split", choices=COUNTS)
    analysis_parser = commands.add_parser("analyze")
    analysis_parser.add_argument("--output", type=Path, default=Path("results/phase2-analysis.json"))
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            matches = []
            for split in ([args.split] if args.split else COUNTS):
                example = load_split(split, args.data).examples.get(args.id)
                if example is not None:
                    matches.append(example)
            if not matches:
                raise ValueError(f"example {args.id!r} was not found in the selected splits")
            for example in matches:
                inspect(example)
        else:
            if args.output.resolve().is_relative_to(args.data.resolve()):
                raise ValueError("analysis output must be outside the source dataset directory")
            result = analyze(args.data)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
