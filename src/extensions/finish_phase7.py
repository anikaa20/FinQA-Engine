"""Score and export a full Phase 7 run with paired outcomes and inference costs."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from src.extensions.compare import compare, ROOT, read, lines, write, digest, index


def finish():
    out = ROOT/"chat"
    run = read(out/"run.json")
    if run["backend"] != "local transformers" or run.get("gold_replay"):
        raise ValueError("An independent full model run is required")
    compare(out,0)
    stats = read(out/"comparison.json")
    report = ["# Phase 7 development comparison", "",
              f'Model {run["model"]} on {run["hardware"]}, {run["parameters"]:,} parameters.',
              "Local generation used no paid API. Times exclude model loading and scoring.",
              "FinQANet ran on CPU with calls counted in batches. LLM calls are individual prompts.",
              "", "| Evidence | Method | Correct / 883 | Accuracy | Failures | Seconds | Calls |",
              "|---|---|---:|---:|---:|---:|---:|"]
    scores = {}
    for label,s in stats.items():
        name,method = label.split("-")
        if s["count"]!=883:
            raise ValueError(label)
        cost = read(ROOT/("finqanet-"+name)/"run.json") if method=="finqanet" else s
        report.append(f'| {name} | {method} | {s["correct"]} | {s["accuracy"]:.2%} | '
                      f'{s["failures"]} | {cost["seconds"]:.1f} | {cost["calls"]} |')
        scores[label]={r["id"]:r["correct"] for r in lines(out/(label+"-scores.jsonl"))}
    if sum(s.get("calls",0) for s in stats.values())!=3532:
        raise ValueError("expected 3532 generations")
    report += ["","## Changes on the same questions","",
               "| First method | Second method | First only correct | Second only correct | Difference (pp) |",
               "|---|---|---:|---:|---:|"]
    pairs = [(f"{n}-{a}",f"{n}-{b}") for n in ("bert","gold") for a,b in
             [("program","direct"),("direct","finqanet"),("program","finqanet")]]
    pairs += [("gold-"+m,"bert-"+m) for m in ("finqanet","direct","program")]
    for a,b in pairs:
        x,y = scores[a],scores[b]
        wins = sum(x[k] and not y[k] for k in x)
        losses = sum(y[k] and not x[k] for k in x)
        report.append(f"| {a} | {b} | {wins} | {losses} | {100*(wins-losses)/883:+.2f} |")
    path = out/"report.md"
    path.write_text("\n".join(report)+"\n",encoding="utf8")
    print(path.read_text(encoding="utf8"))
    files = [p for p in out.iterdir() if p.is_file() and p.name!="hashes.json"]
    write(out/"hashes.json",{p.name:digest(p) for p in files})
    target = Path("phase7-results.zip")
    with ZipFile(target,"w",ZIP_DEFLATED) as z:
        for p in files+[out/"hashes.json"]:
            z.write(p,"chat/"+p.name)
    with ZipFile(target) as z:
        if z.testzip():
            raise ValueError("corrupt archive")
    print(target.resolve(),digest(target))


if __name__=="__main__":
    finish()
