"""Summarize paired official answers from the two frozen FinQANet runs."""
from collections import Counter
from upstream.evaluate import eval_program
from src.extensions.phase7 import ROOT, data, read, write, emit, index, digest


def main():
    refs = data()
    rows = {k:dict(id=k) for k in refs}
    for name in ("bert","gold"):
        out = ROOT/("finqanet-"+name)
        if read(out/"run.json")["evidence"]!=digest(ROOT/(name+".jsonl")):
            raise ValueError("changed evidence")
        outputs = index(read(out/"official.json"),refs)
        for key,p in outputs.items():
            invalid,answer = eval_program(p["predicted"],refs[key]["table"])
            rows[key][name] = not invalid and answer==refs[key]["qa"]["exe_ans"]
        if sum(r[name] for r in rows.values())/len(rows)!=read(out/"metrics.json")["execution_accuracy"]:
            raise ValueError("inconsistent scores")
    counts = Counter(("both" if r["bert"] else "gold_only") if r["gold"] else
                     ("bert_only" if r["bert"] else "neither") for r in rows.values())
    emit(ROOT/"paired.jsonl",rows.values())
    write(ROOT/"paired.json",counts)
    print(counts)


if __name__=="__main__":
    main()

