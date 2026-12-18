"""FinQA inference and separate, ID-checked offline scoring."""
import argparse
from collections import Counter
from hashlib import file_digest
import importlib.metadata as metadata
import os
from pathlib import Path
import platform
import random
from statistics import mean
import sys

from .executor import execute, steps
from .generator_inputs import convert, encode, page
from .phase5 import read, write, emit, lines, records, predict

CONFIG = Path("configs/reproduction/phase5.json")
OFFICIAL = Path("upstream/evaluate.py")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def index(rows, ids):
    rows = list(rows)
    mapping = {r["id"]: r for r in rows}
    if len(mapping) != len(rows) or set(mapping) != set(ids):
        raise ValueError("duplicate, missing or unexpected prediction IDs")
    return mapping


def report(row):
    return {k: row[k] for k in ("id", "table", "pre_text", "post_text")} | {
        "qa": {"question": row["qa"]["question"]}}


def retrieval(rows, gold):
    metrics = {}
    for k in (3, 5):
        recalls = []
        for row in rows:
            expected = set(gold[row["id"]]["qa"]["gold_inds"])
            found = {x[0] for x in row["ranking"][:k]}
            recalls.append(len(expected & found) / len(expected))
        metrics[f"macro_recall_at_{k}"] = mean(recalls)
        metrics[f"all_facts_at_{k}"] = recalls.count(1) / len(rows)
    return metrics


def generate(items, cfg, args):
    os.environ["USE_TF"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    if args.text_only:
        import transformers.utils.import_utils as utils
        utils._torchvision_available = False
    from transformers import BertTokenizerFast, BertModel, BertConfig
    from safetensors.torch import load_model
    from .generator import Generator
    from .bert_retriever import BertRanker

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    if args.device == "cpu":
        torch.set_num_threads(4)
    path = args.checkpoint
    tok = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    if args.split == "test" or args.live:
        root = Path(cfg["retriever"])
        retriever = root / read(root/"best.json")["checkpoint"]
        ranker = BertRanker.from_checkpoint(retriever, args.device)
        for i, row in enumerate(items, 1):
            ranked = ranker.rank(row["qa"]["question"], page(row, args.split))
            row["ranking"] = [[c.candidate_id, c.text] for c, _ in ranked]
            if i == 1 or i % 10 == 0 or i == len(items):
                print("Retrieved", i, "of", len(items), flush=True)
        del ranker
    net = Generator(BertModel(BertConfig.from_pretrained(path), add_pooling_layer=False), cfg)
    load_model(net, str(path/"model.safetensors"))
    features = [encode(evidence(r, args.split, cfg), tok, cfg) for r in items]
    return predict(net.to(args.device), features, cfg, args.device)


def evidence(row, split, cfg):
    return convert(row, split, [x[0] for x in row["ranking"]], cfg)


def infer(args, cfg, dataset, manifest):
    root = Path(cfg["retriever"])
    hashes = read(root/"artifact-sha256.json")
    folder = read(root/"best.json")["checkpoint"]
    for name in hashes:
        if name.startswith(folder + "/") or name == "bert-dev-traces.jsonl":
            if digest(root/name) != hashes[name]:
                raise ValueError(name)
    if hashes[folder + "/model.safetensors"] != cfg["weights_sha256"]:
        raise ValueError("retriever weights")
    items = [report(r) for r in dataset]
    if args.split == "dev" and not args.live:
        cache = {r["id"]: r for r in lines(root/"bert-dev-traces.jsonl")}
        for row in items:
            saved = cache[row["id"]]
            if saved["question"] != row["qa"]["question"]:
                raise ValueError("question mismatch")
            row["ranking"] = [[c["candidate_id"], c["text"]] for c in saved["top_candidates"]]
        manifest["dev_cache_sha256"] = hashes["bert-dev-traces.jsonl"]
    if args.mode == "retrieval":
        return [dict(id=r["id"], ranking=r["ranking"]) for r in items]
    if args.predictions:
        manifest["prediction_sha256"] = digest(args.predictions)
        predictions = lines(args.predictions)
    else:
        saved = read(args.checkpoint/"generator.json")
        if saved != cfg and not args.smoke:
            raise ValueError("expected full Phase 5 config")
        if any(saved[k] != cfg[k] for k in ("splits", "retriever", "weights_sha256")):
            raise ValueError("incompatible checkpoint")
        manifest["generator_files"] = {p.name: digest(p) for p in args.checkpoint.iterdir() if p.is_file()}
        manifest["config"] = cfg = saved
        predictions = generate(items, cfg, args)
    preds = index(predictions, [r["id"] for r in items])
    outputs = []
    for row in items:
        item = evidence(row, args.split, cfg)
        program = preds[row["id"]]["program"]
        outputs.append(dict(id=row["id"], question=item["question"], ranking=row["ranking"][:5],
                            facts=item["facts"], program=program, execution=execute(program, row["table"])))
    return outputs


def score(rows, gold, out):
    from upstream import evaluate
    official, failures, differences = [], Counter(), []
    correct = 0
    for row in rows:
        key = row["id"]
        result = execute(row["program"], gold[key]["table"])
        if result != row["execution"]:
            raise ValueError("execution trace changed")
        if result["error"]:
            failures[result["error"]["code"]] += 1
        elif result["answer"] == gold[key]["qa"]["exe_ans"]:
            correct += 1
        try:
            tokens = [t for op, a, b in steps(row["program"]) for t in (op+"(", a, b, ")")]
        except ValueError:
            # A deliberately invalid operation keeps malformed outputs in the denominator.
            tokens = ["invalid(", "none", "none", ")"]
        tokens.append("EOF")
        official.append(dict(id=key, predicted=tokens))
        invalid, answer = evaluate.eval_program(tokens, gold[key]["table"])
        if bool(invalid) != bool(result["error"]) or (not invalid and answer != result["answer"]):
            differences.append(key)
    write(out/"official.json", official)
    write(out/"references.json", list(gold.values()))
    exe, prog = evaluate.evaluate_result(out/"official.json", out/"references.json")
    return dict(execution_accuracy=exe, program_accuracy=prog, strict_execution_accuracy=correct/len(rows),
                failure_rate=sum(failures.values())/len(rows), failures=dict(failures),
                executor_disagreements=differences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["infer", "score", "retrieval"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--predictions", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    for flag in ("smoke", "live", "text-only"):
        parser.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.mode == "infer" and not (args.predictions or args.checkpoint):
        parser.error("provide --checkpoint or --predictions")
    if args.mode == "score" and not args.run:
        parser.error("provide --run pointing to inference outputs")
    if args.split == "test" and (args.smoke or args.predictions or args.mode == "retrieval"):
        parser.error("test requires full checkpoint inference followed by separate scoring")
    if args.live and not args.checkpoint:
        parser.error("live retrieval requires checkpoint inference")
    cfg = read(CONFIG)
    data = records(cfg, args.split)
    if args.smoke:
        data = data[:4]
    ids = [r["id"] for r in data]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=cfg, command=sys.argv, python=sys.version, hardware=platform.processor(),
                    split=args.split, smoke=args.smoke, count=len(ids),
                    sources={str(p):digest(p) for p in Path("src/reproduction").glob("*.py")},
                    packages=sorted(f"{d.name}=={d.version}" for d in metadata.distributions()))
    if args.mode == "score":
        path = args.run/"answers.jsonl"
        source = read(args.run/"run.json")
        if source["answers_sha256"] != digest(path):
            raise ValueError("changed predictions")
        manifest.update(answers_sha256=digest(path), evaluator_sha256=digest(OFFICIAL))
        rows = list(index(lines(path), ids).values())
    else:
        rows = infer(args, cfg, data, manifest)
        if args.mode == "infer":
            emit(out/"answers.jsonl", rows)
            manifest["answers_sha256"] = digest(out/"answers.jsonl")
    write(out/"run.json", manifest)
    if args.mode != "infer":
        gold = {r["id"]: r for r in data}
        metrics = dict(count=len(rows), split=args.split, smoke=args.smoke, **retrieval(rows, gold))
        if args.mode == "score":
            metrics.update(score(rows, gold, out))
        write(out/"metrics.json", metrics)
        print(metrics)


if __name__ == "__main__":
    main()
