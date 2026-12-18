"""Post-scoring diagnostics, with mutually exclusive first observed differences."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

from upstream.evaluate import eval_program
from src.reproduction.phase6 import read, lines, index, emit, write, digest, steps


def analyze(split):
    root = Path("results") / ("phase6-" + split)
    run = Path("experiments/runs") / root.name
    if not (run / "run.json").exists():
        run = run.with_name(run.name + "-full")
    path = run / "answers.jsonl"
    if digest(path) != read(root / "run.json")["answers_sha256"]:
        raise ValueError("Changed predictions")
    refs = {r["id"]: r for r in read(root / "references.json")}
    outputs = index(lines(path), refs)
    official = index(read(root / "official.json"), refs)
    groups = defaultdict(Counter)
    details = []
    for key, row in outputs.items():
        ref = refs[key]
        qa = ref["qa"]
        expected = set(qa["gold_inds"])
        missing = expected - {k for k, _ in row["facts"]}
        outside = expected - {k for k, _ in row["ranking"]}
        invalid, answer = eval_program(official[key]["predicted"], ref["table"])
        ops = [x[0] for x in steps(qa["program"])]
        pred = official[key]["predicted"][:-1:4]
        if not invalid and answer == qa["exe_ans"]:
            category = "correct"
        elif invalid:
            category = "execution_failure"
        elif outside:
            category = "missing_from_top5"
        elif missing:
            category = "dropped_during_selection"
        elif len(pred) != len(ops):
            category = "step_count"
        elif pred != [op + "(" for op in ops]:
            category = "operator_sequence"
        else:
            category = "operands_or_references"
        source = "+".join(sorted({k.split("_")[0] for k in expected}))
        for group in ("overall", source, "multi_step" if len(ops)>1 else "single_step",
                      "incomplete" if missing else "complete"):
            groups[group][category] += 1
        details.append(dict(id=key, category=category, missing=sorted(missing),
                            predicted=row["program"], reference=qa["program"],
                            answer=answer, expected=qa["exe_ans"]))
    if groups["overall"]["correct"] != read(root/"audit.json")["execution_correct"]:
        raise ValueError("Recount mismatch")
    emit(root/"diagnostics.jsonl", details)
    write(root/"breakdown.json", groups)
    print(dict(groups))


if __name__ == "__main__":
    analyze(sys.argv[1])
