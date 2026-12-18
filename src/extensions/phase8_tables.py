"""Export tidy Phase 8 tables and check denominators against the per-ID outputs."""
import csv
from collections import Counter
from src.extensions.phase8 import OUT,read,lines


def table(name,header,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    breakdown, pairs, errors = [],[],[]
    for split,n in [("dev",883),("test",1147)]:
        systems = read(OUT/f"{split}-breakdown.json")
        samples = list(lines(OUT/f"{split}-correct.jsonl"))
        assert len(samples)==len({r["id"] for r in samples})==n
        wrong = {(r["id"],name) for r in samples for name in systems if not r[name]}
        counts = Counter()
        for r in lines(OUT/f"{split}-errors.jsonl"):
            wrong.remove((r["id"],r["system"]))
            assert r["labels"]
            counts.update((r["system"],label) for label in r["labels"])
        assert not wrong
        for name,stats in systems.items():
            groups = stats["groups"]
            for dim in ["steps","depth","facts","source","percentage","change_over_time","final"]:
                cells = [v for k,v in groups.items() if k.startswith(dim+":")]
                assert sum(v["n"] for v in cells)==n
                assert sum(v["correct"] for v in cells)==n-stats["errors"]
            for group,cell in groups.items():
                kind,_,level = group.partition(":")
                breakdown.append((split,name,kind,level,cell["n"],cell["correct"],round(100*cell["accuracy"],3)))
            for label,x in stats["labels"].items():
                assert counts[name,label]==x
                errors.append((split,name,label,x,stats["errors"],round(100*x/stats["errors"],3)))
        for names,v in read(OUT/f"{split}-pairs.json").items():
            a,b = names.split(" vs ")
            assert v["first_only"]-v["second_only"]==systems[b]["errors"]-systems[a]["errors"]
            pairs.append((split,a,b,n,v["first_only"],v["second_only"],
                          *[round(x,3) for x in [v["delta_pp"],*v["ci_pp"]]]))
    table("complexity.csv","split system dimension level n correct accuracy_pct".split(),breakdown)
    table("labels.csv","split system label count total_errors percent_of_errors".split(),errors)
    table("ablations.csv","split first second n first_only second_only delta_pp low_pp high_pp".split(),pairs)
    print("Checked all IDs, error counts, subgroup denominators and paired deltas.")


if __name__=="__main__":
    main()

