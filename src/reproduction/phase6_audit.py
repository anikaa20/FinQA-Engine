"""Check Phase 5 export integrity and independently recount Phase 6 results."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from .phase5 import evaluate, read, write, lines, records
from .phase6 import CONFIG, digest, index
from upstream.evaluate import eval_program


def audit(split):
    root = Path("transfer/phase5-export")
    archive = Path("transfer/phase5-kaggle/phase5.zip")
    run = root / "run"
    manifest = read(root/"artifact-sha256.json")
    with ZipFile(archive) as z:
        if (z.read("artifact-sha256.json") != (root/"artifact-sha256.json").read_bytes()
                or set(z.namelist()) != set(manifest) | {"artifact-sha256.json"}
                or len(z.namelist()) != len(manifest)+1):
            raise ValueError("archive manifest")
    for name, expected in manifest.items():
        if not (root/name).resolve().is_relative_to(root.resolve()) or digest(root/name) != expected:
            raise ValueError(name)
    summary = read(Path("results/phase5-training.json"))
    best = read(run/"best.json")
    cfg = read(CONFIG)
    if (read(run/"history.json") != summary["history"]
            or best != max(summary["history"], key=lambda x: x["dev_exact_match"])
            or read(run/"reload.json") != {"matched": 883, "mode": "train"}
            or digest(run/"dev-predictions.jsonl") != digest(run/f"dev-{best['epoch']:02d}.jsonl")
            or read(run/"best/generator.json") != cfg):
        raise ValueError("Phase 5 selection")
    out = Path("results") / ("phase6-" + split)
    inference = Path("experiments/runs") / out.name
    if split == "test" and not (inference/"run.json").exists():
        inference = inference.with_name("phase6-test-full")
    provenance = read(inference/"run.json")
    if split == "dev":
        if provenance["prediction_sha256"] != manifest["run/dev-predictions.jsonl"]:
            raise ValueError("dev source")
    elif provenance["generator_files"]["model.safetensors"] != manifest["run/best/model.safetensors"]:
        raise ValueError("test weights")
    gold = {r["id"]: r for r in records(cfg, split)}
    answers = index(lines(inference/"answers.jsonl"), gold)
    official = index(read(out/"official.json"), gold)
    metrics = read(out/"metrics.json")
    failed = []
    correct = 0
    for key, r in gold.items():
        invalid, answer = eval_program(official[key]["predicted"], r["table"])
        if invalid:
            failed.append(dict(id=key, program=answers[key]["program"], local_error=answers[key]["execution"]["error"]))
        elif answer == r["qa"]["exe_ans"]:
            correct += 1
    n = len(gold)
    if correct/n != metrics["execution_accuracy"] or n != metrics["count"]:
        raise ValueError("execution recount")
    result = dict(split=split, count=n, archive_sha256=digest(archive), verified_files=len(manifest),
                  checkpoint_sha256=manifest["run/best/model.safetensors"], epoch=best["epoch"],
                  execution_correct=correct, program_correct=round(metrics["program_accuracy"]*n),
                  official_failure_rate=len(failed)/n, official_failures=failed,
                  local_failure_rate=metrics["failure_rate"])
    if split == "dev":
        score = evaluate(answers.values(), {k:r["qa"]["program"] for k,r in gold.items()})
        if score != best["dev_exact_match"]:
            raise ValueError("dev exact match")
        result["dev_token_matches"] = round(score*n)
    write(out/"audit.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    audit(parser.parse_args().split)
