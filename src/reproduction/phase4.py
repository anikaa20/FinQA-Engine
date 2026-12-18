"""Prepare, train, and score the FinQA BERT fact retriever."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import distributions
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .dataset import load_split
from .phase1 import COUNTS, OFFICIAL_COMMIT, artifacts, hardware
from .phase3 import candidates_for, summarize, trace
from .retrieval import Candidate, align_evidence


CUTOFFS = (3, 5)


@dataclass(frozen=True)
class Pair:
    question: str
    candidate: Candidate
    label: int


def build_pools(examples):
    positives, negatives, exclusions = [], [], []
    for example in examples:
        if example.split != "train":
            raise ValueError(f"training pairs require train records, got {example.split}")
        candidates = candidates_for(example)
        gold, issues = align_evidence(candidates, example.supporting_facts)
        if issues:
            exclusions.append({
                "id": example.id, "reason": "unresolved evidence; whole question excluded",
                "issues": issues, "candidates_excluded": len(candidates),
                "aligned_positives_excluded": len(gold),
            })
            continue
        gold_ids = set(gold.values())
        for candidate in candidates:
            label = int(candidate.candidate_id in gold_ids)
            (positives if label else negatives).append(Pair(example.question, candidate, label))
    return positives, negatives, exclusions


def sample_epoch(positives, negatives, ratio, seed, epoch):
    rng = random.Random(seed + epoch - 1)
    sampled = rng.sample(negatives, min(len(negatives), ratio * len(positives)))
    pairs = positives + sampled
    rng.shuffle(pairs)
    return pairs


def load_data(directory):
    train, dev = (load_split(split, directory) for split in ("train", "dev"))
    for name, data in (("train", train), ("dev", dev)):
        if len(data.examples) != COUNTS[name]:
            raise ValueError(f"{name}: expected {COUNTS[name]} examples, got {len(data.examples)}")
    train_pages = {example.report_page for example in train.examples.values()}
    dev_pages = {example.report_page for example in dev.examples.values()}
    if train.examples.keys() & dev.examples.keys() or train_pages & dev_pages:
        raise ValueError("train and dev overlap by example ID or report page")
    return train, dev


def pair_report(train, dev, config, positives, negatives, exclusions):
    epoch_negatives = min(config["negative_ratio"] * len(positives), len(negatives))
    total = len(positives) + epoch_negatives
    return {
        "config": config, "expected_upstream_commit": OFFICIAL_COMMIT,
        "pinned_commit_provenance": "unverified", "legacy_environment": "unverified",
        "train_sha256": train.sha256, "dev_sha256": dev.sha256,
        "train_questions": len(train.examples),
        "eligible_train_questions": len(train.examples) - len(exclusions),
        "excluded_train_questions": len(exclusions), "exclusions": exclusions,
        "positive_pool": len(positives), "negative_pool": len(negatives),
        "positive_per_epoch": len(positives), "negative_per_epoch": epoch_negatives,
        "pairs_per_epoch": total,
        "positive_fraction_per_epoch": len(positives) / total,
        "dev_questions": len(dev.examples),
        "dev_candidate_pairs": sum(len(candidates_for(example)) for example in dev.examples.values()),
    }


def evaluate(dev, ranker):
    traces = [trace(example, ranker, CUTOFFS) for example in dev.examples.values()]
    return traces, summarize(traces, CUTOFFS)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_evaluation(output, traces, metrics, dev_hash, checkpoint):
    write_json(output / "bert-dev-summary.json", {
        "dev_sha256": dev_hash, "checkpoint": checkpoint, "dev": metrics,
    })
    with (output / "bert-dev-traces.jsonl").open("w", encoding="utf-8") as file:
        for row in traces:
            file.write(json.dumps(row, allow_nan=False) + "\n")


def compare(bert_path, baseline_path, output):
    def read_results(directory, summary_name, trace_name):
        summary = json.loads((directory / summary_name).read_bytes())
        rows = {}
        with (directory / trace_name).open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"{trace_name}: duplicate trace ID {row['id']}")
                rows[row["id"]] = row
        return summary, rows

    bert_summary, bert = read_results(bert_path, "bert-dev-summary.json", "bert-dev-traces.jsonl")
    tfidf_summary, tfidf = read_results(baseline_path, "phase3-summary.json", "phase3-dev-traces.jsonl")
    if bert_summary["dev_sha256"] != tfidf_summary["dev_sha256"] or bert.keys() != tfidf.keys():
        raise ValueError("BERT and TF-IDF must cover identical dev data")
    changes = []
    for identifier, row in bert.items():
        base = tfidf[identifier]
        for field in ("split", "question", "candidate_count", "gold_keys", "evidence_source",
                      "alignment_issues"):
            if row[field] != base[field]:
                raise ValueError(f"incompatible trace {identifier}: {field} differs")
        for k in CUTOFFS:
            key = str(k)
            if not row["metrics"]:
                continue
            old, new = base["metrics"][key], row["metrics"][key]
            if old["hits"] != new["hits"]:
                changes.append({"id": identifier, "k": k, "question": row["question"],
                                "direction": "improved" if new["hits"] > old["hits"] else "worsened",
                                "tfidf_gold_ranks": base["gold_ranks"], "bert_gold_ranks": row["gold_ranks"],
                                "tfidf": old, "bert": new})
    write_json(output, {"dev_sha256": bert_summary["dev_sha256"],
                        "bert": summarize(list(bert.values()), CUTOFFS),
                        "tfidf": summarize(list(tfidf.values()), CUTOFFS),
                        "changed_examples": changes})


def train_model(args, config, dev, positives, negatives, report):
    from .bert_retriever import BertRanker

    ranker = BertRanker.pretrained(config, args.device, args.weights, args.offline)
    optimizer = ranker.torch.optim.Adam(ranker.model.parameters(), lr=config["learning_rate"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "run.json", {
        **report, "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "packages": sorted(f"{d.metadata['Name']}=={d.version}" for d in distributions()),
        "hardware": hardware(), "model_runtime": ranker.runtime(),
        "weights": str(args.weights) if args.weights else config["model"],
        "local_weight_hashes": artifacts([args.weights / "model.safetensors"]) if args.weights else [],
    })
    best = -1.0
    history = []
    for epoch in range(1, config["epochs"] + 1):
        pairs = sample_epoch(positives, negatives, config["negative_ratio"], config["seed"], epoch)
        loss = ranker.train_epoch(pairs, optimizer)
        traces, metrics = evaluate(dev, ranker)
        score = metrics["overall"]["metrics"]["5"]["macro_recall_pct"]
        if score is None:
            raise ValueError("no eligible development questions for checkpoint selection")
        checkpoint = args.output / f"epoch-{epoch:02d}"
        ranker.save(checkpoint)
        history.append({"epoch": epoch, "loss_per_pair": loss, "dev": metrics})
        write_json(args.output / "history.json", history)
        print(f"epoch {epoch}: dev macro recall@5 {score:.2f}%", flush=True)
        if score > best:
            best = score
            write_evaluation(args.output, traces, metrics, dev.sha256, checkpoint.name)
            write_json(args.output / "best.json", {"checkpoint": checkpoint.name, "macro_recall_at_5_pct": best})


def smoke_model(args, config, train):
    from .bert_retriever import BertRanker

    ranker = BertRanker.pretrained(config, args.device, args.weights, args.offline)
    torch = ranker.torch
    positives, negatives, _ = build_pools(train.examples.values())
    epoch_pairs = sample_epoch(positives, negatives, config["negative_ratio"], config["seed"], 1)
    pairs = epoch_pairs[:config["batch_size"]]
    questions = [pair.question for pair in pairs]
    candidates = [pair.candidate for pair in pairs]
    inputs = ranker.batch(questions, candidates)
    if (inputs["input_ids"].shape[0] != len(pairs)
            or inputs["input_ids"].shape[1] > config["max_length"]
            or not (inputs["input_ids"][:, 0] == ranker.tokenizer.cls_token_id).all().item()):
        raise RuntimeError("smoke tokenization produced unexpected input IDs")
    original = ranker.model.classifier.weight.detach().clone()
    optimizer = torch.optim.Adam(ranker.model.parameters(), lr=config["learning_rate"])
    loss = ranker.train_epoch(pairs, optimizer)
    grad = ranker.model.bert.embeddings.word_embeddings.weight.grad
    if (not torch.isfinite(torch.tensor(loss)).item() or grad is None
            or not torch.isfinite(grad).all().item() or not torch.count_nonzero(grad).item()
            or torch.equal(original, ranker.model.classifier.weight)):
        raise RuntimeError("smoke training step did not produce finite gradients and an updated classifier")
    ranker.model.eval()
    with torch.inference_mode():
        expected = ranker.model(**inputs).cpu()
    if expected.shape != (len(pairs), 2) or not torch.isfinite(expected).all().item():
        raise RuntimeError("smoke forward pass produced invalid logits")
    timing = None
    if args.cpu_benchmark_batches:
        # The smoke optimizer step above warms up the training path. Use the
        # same sampled epoch and optimizer for the next few full batches.
        size = len(pairs)
        timed = epoch_pairs[size:size * (1 + args.cpu_benchmark_batches)]
        if len(timed) != size * args.cpu_benchmark_batches:
            raise ValueError("too few eligible pairs for the requested CPU benchmark")
        start = perf_counter()
        timed_loss = ranker.train_epoch(timed, optimizer)
        elapsed = perf_counter() - start
        if not torch.isfinite(torch.tensor(timed_loss)).item():
            raise RuntimeError("CPU timing run produced nonfinite loss")
        throughput = len(timed) / elapsed
        timing = {
            "label": "CPU training-step timing only; full-epoch extrapolation",
            "timed_batches": args.cpu_benchmark_batches, "batch_size": size,
            "elapsed_seconds": elapsed, "pairs_per_second": throughput,
            "epoch_pairs": len(epoch_pairs),
            "estimated_epoch_seconds": len(epoch_pairs) / throughput,
            "estimated_epoch_hours": len(epoch_pairs) / throughput / 3600,
            "torch_threads": torch.get_num_threads(),
            "excludes": ["environment and model setup", "dataset and pair preparation",
                         "warmup", "dev scoring", "checkpoint I/O and reload"],
        }
        # Compare the state that is actually saved after all smoke updates.
        ranker.model.eval()
        with torch.inference_mode():
            expected = ranker.model(**inputs).cpu()
    with TemporaryDirectory(prefix="finqa-bert-smoke-") as temporary:
        checkpoint = Path(temporary) / "SMOKE-ONLY-disposable-checkpoint"
        ranker.save(checkpoint)
        del grad, optimizer, ranker
        if args.device == "cuda":
            torch.cuda.empty_cache()
        restored = BertRanker.from_checkpoint(checkpoint, args.device)
        restored_inputs = restored.batch(questions, candidates)
        for name, value in inputs.items():
            torch.testing.assert_close(restored_inputs[name], value, rtol=0, atol=0)
        restored.model.eval()
        with torch.inference_mode():
            actual = restored.model(**restored_inputs).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    print(json.dumps({"status": "passed", "purpose": "smoke only; no trained artifact retained",
                      "pairs": len(pairs), "loss_per_pair": loss, "cpu_timing": timing,
                      "checkpoint_logits_max_abs_delta": (actual - expected).abs().max().item(),
                      "runtime": restored.runtime()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/official"))
    parser.add_argument("--config", type=Path, default=Path("configs/reproduction/phase4-gpu.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--output", type=Path, default=Path("results/phase4-pairs.json"))
    for name in ("train", "smoke", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu" if name == "smoke" else "cuda")
        if name == "predict":
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        else:
            command.add_argument("--weights", type=Path)
            command.add_argument("--offline", action="store_true")
        if name == "train":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--allow-cpu-training", action="store_true")
        if name == "smoke":
            command.add_argument("--cpu-benchmark-batches", type=int, choices=range(6), default=0)
    comparison = commands.add_parser("compare")
    comparison.add_argument("--bert", type=Path, required=True)
    comparison.add_argument("--baseline", type=Path, default=Path("results"))
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if hasattr(args, "output") and args.output.resolve().is_relative_to(args.data.resolve()):
            raise ValueError("output must be outside the input dataset directory")
        if args.command == "compare":
            compare(args.bert, args.baseline, args.output)
            return
        train, dev = load_data(args.data)
        if args.command == "predict":
            from .bert_retriever import BertRanker

            model = BertRanker.from_checkpoint(args.checkpoint, args.device)
            traces, metrics = evaluate(dev, model)
            args.output.mkdir(parents=True, exist_ok=False)
            write_evaluation(args.output, traces, metrics, dev.sha256, str(args.checkpoint))
            return
        config = json.loads(args.config.read_bytes())
        for key in ("negative_ratio", "max_length", "batch_size", "eval_batch_size", "epochs"):
            if type(config[key]) is not int or config[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 3 <= config["max_length"] <= 512:
            raise ValueError("BERT pair length must be between 3 and 512")
        if args.command == "smoke":
            if args.cpu_benchmark_batches and args.device != "cpu":
                raise ValueError("--cpu-benchmark-batches requires --device cpu")
            smoke_model(args, config, train)
            return
        positives, negatives, exclusions = build_pools(train.examples.values())
        report = pair_report(train, dev, config, positives, negatives, exclusions)
        if args.command == "prepare":
            write_json(args.output, report)
            print(args.output)
        elif args.device == "cpu" and not args.allow_cpu_training:
            raise ValueError("full CPU training requires --allow-cpu-training")
        else:
            train_model(args, config, dev, positives, negatives, report)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
