# Independent public test execution recount using the upstream scorer.
"""Recount a fresh public test run with the upstream executor, independently of Kaggle archives."""
import argparse
import json
from pathlib import Path

from src.reproduction.evaluation import CONFIG, digest, index, read, records
from upstream.evaluate import eval_program


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores",type=Path)
    parser.add_argument("inference",type=Path)
    args = parser.parse_args()
    refs = {r["id"]:r for r in records(read(CONFIG),"test")}
    run = read(args.scores/"run.json")
    if run["split"]!="test" or digest(args.inference/"answers.jsonl")!=run["answers_sha256"]:
        raise ValueError("Expected matching test predictions")
    official = index(read(args.scores/"official.json"),refs)
    count = 0
    for key,r in refs.items():
        invalid,answer = eval_program(official[key]["predicted"],r["table"])
        count += int(not invalid and answer==r["qa"]["exe_ans"])
    if count/len(refs)!=read(args.scores/"metrics.json")["execution_accuracy"]:
        raise ValueError("Recount failed")
    summary = dict(split="test",count=len(refs),execution_correct=count,
                   answers_sha256=run["answers_sha256"],scope="execution recount only")
    with (args.scores/"recount.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2)
    print(summary)


if __name__=="__main__":
    main()
