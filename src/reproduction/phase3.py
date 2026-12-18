"""Fit TF-IDF on training candidates and evaluate development retrieval."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from .dataset import load_split
from .phase1 import COUNTS, OFFICIAL_COMMIT
from .retrieval import Tfidf, align_evidence, prepare_candidates


def candidates_for(example):
    return prepare_candidates(example.id, example.split, example.pre_text,
                              example.table, example.post_text)


def fit_baseline(train, pattern):
    model = Tfidf(pattern)
    model.fit(candidate.text for example in train.examples.values()
              for candidate in candidates_for(example))
    return model


def trace(example, model, cutoffs):
    candidates = candidates_for(example)
    ranked = model.rank(example.question, candidates)
    gold, issues = align_evidence(candidates, example.supporting_facts)
    ranks = {candidate.candidate_id: rank for rank, (candidate, _) in enumerate(ranked, 1)}
    sources = {key.split("_", 1)[0] for key in example.supporting_facts}
    metrics = {}
    if not issues:
        for k in cutoffs:
            hits = sum(ranks[candidate_id] <= k for candidate_id in gold.values())
            metrics[str(k)] = {"hits": hits, "recall": hits / len(gold), "all": hits == len(gold)}
    return {
        "id": example.id, "split": example.split, "question": example.question,
        "evidence_source": "mixed" if len(sources) == 2 else sources.pop(),
        "candidate_count": len(candidates),
        "gold_keys": list(example.supporting_facts),
        "gold_ranks": {key: ranks[candidate_id] for key, candidate_id in gold.items()},
        "alignment_issues": issues, "metrics": metrics,
        "top_candidates": [
            {**asdict(candidate), "rank": rank, "score": score}
            for rank, (candidate, score) in enumerate(ranked[:max(cutoffs)], 1)
        ],
    }


def summarize(traces, cutoffs):
    groups = {"overall": traces}
    for source in ("table", "text", "mixed"):
        groups[source] = [row for row in traces if row["evidence_source"] == source]
    summary = {}
    for source, rows in groups.items():
        eligible = [row for row in rows if not row["alignment_issues"]]
        summary[source] = {
            "questions": len(rows), "eligible_questions": len(eligible),
            "excluded_unmapped_questions": len(rows) - len(eligible),
            "eligible_gold_facts": sum(len(row["gold_keys"]) for row in eligible),
            "metrics": {},
        }
        for k in cutoffs:
            values = [row["metrics"][str(k)] for row in eligible]
            summary[source]["metrics"][str(k)] = {
                "macro_recall_pct": 100 * mean(value["recall"] for value in values) if values else None,
                "all_facts_pct": 100 * mean(value["all"] for value in values) if values else None,
                "all_facts_count": sum(value["all"] for value in values),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/official"))
    parser.add_argument("--config", type=Path, default=Path("configs/reproduction/phase3.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        if args.output_dir.resolve().is_relative_to(args.data.resolve()):
            raise ValueError("output directory must be outside the dataset directory")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        cutoffs = config["evaluation"]["cutoffs"]
        if not cutoffs or any(type(k) is not int or k < 1 for k in cutoffs):
            raise ValueError("evaluation.cutoffs must contain positive integers")
        train = load_split("train", args.data)
        dev = load_split("dev", args.data)
        for split, data in (("train", train), ("dev", dev)):
            if len(data.examples) != COUNTS[split]:
                raise ValueError(f"{split}: expected {COUNTS[split]} examples, got {len(data.examples)}")
        model = fit_baseline(train, config["retriever"]["token_pattern"])
        train_issues = []
        for example in train.examples.values():
            _, issues = align_evidence(candidates_for(example), example.supporting_facts)
            train_issues.extend({"id": example.id, **issue} for issue in issues)
        traces = [trace(example, model, cutoffs) for example in dev.examples.values()]
        summary = {
            "configuration": config, "expected_upstream_commit": OFFICIAL_COMMIT,
            "pinned_commit_provenance": "unverified", "legacy_environment": "unverified",
            "train_sha256": train.sha256, "dev_sha256": dev.sha256,
            "fit_documents": model.document_count, "fit_vocabulary_size": len(model.idf),
            "train_unmapped_questions": len({issue["id"] for issue in train_issues}),
            "train_alignment_issues": train_issues,
            "dev_alignment_issues": [
                {"id": row["id"], **issue} for row in traces for issue in row["alignment_issues"]
            ],
            "dev": summarize(traces, cutoffs),
        }
        for name, content in (
            ("phase3-summary.json", json.dumps(summary, indent=2) + "\n"),
            ("phase3-dev-traces.jsonl", "".join(json.dumps(row) + "\n" for row in traces)),
        ):
            path = args.output_dir / name
            path.write_text(content, encoding="utf-8")
            print(path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
