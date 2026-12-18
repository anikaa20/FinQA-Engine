"""Post-inference diagnostics. All labels are observations or review flags, never training inputs."""
from collections import Counter, defaultdict
from itertools import chain
import math
from pathlib import Path
import re
import numpy as np

from src.extensions.phase7 import (BASE, ROOT, CFG, CACHE, digest, index, read, lines,
    write, emit, records, manifest)
from src.extensions.phase8_ablation import PLAN, OUT, answer
from src.reproduction.executor import steps
from src.reproduction.generator_inputs import NUMBER, numeric

REVIEW = {
    "FIS/2016/page_31.pdf-4": ("reference_review","Question specifies 100000 invested but reference scales by 1000000."),
    "JPM/2018/page_110.pdf-4": ("ambiguous_reasoning","Decrease magnitude versus signed change."),
    "IP/2009/page_45.pdf-3": ("ambiguous_reasoning","Variation does not specify signed change versus magnitude."),
    "ZBH/2003/page_40.pdf-1": ("ambiguous_reasoning","Difference of rates can be stated as a fraction or percentage points."),
    "JPM/2007/page_147.pdf-1": ("reference_review","Question asks for a share but reference adds the part and total."),
    "BDX/2019/page_45.pdf-1": ("reference_review","Reference subtracts 45.6 from one although debt is 45.6%."),
}


def dimensions(qa):
    question = qa["question"].lower()
    keys = qa["gold_inds"]
    ops = [op for op,_,_ in steps(qa["program"])]
    source = {k.split("_")[0] for k in keys}
    pct = bool(re.search(r"%|percent|basis points?|\bbps\b",question))
    change = bool(re.search(r"chang|increas|decreas|grew|growth|declin|reduc|variation|rise|fell|difference",question))
    years = set(re.findall(r"\b(?:19|20)\d\d\b",question))
    time = len(years)>=2 or bool(re.search(r"year.over.year|prior year|previous year|annual|from .+ to |over .+ years?",question))
    return ["overall",f"steps:{len(ops)}",f"facts:{len(keys)}",
            "depth:"+("one" if len(ops)==1 else "multi"),
            "source:"+("mixed" if len(source)>1 else next(iter(source))),
            "percentage:"+str(pct),"change_over_time:"+str(change and time),
            "final:"+ops[-1],*["contains:"+op for op in sorted(set(ops))]]


def scaled(a,b,factor):
    if type(a) not in (int,float) or type(b) not in (int,float) or not a or not b:
        return False
    return any(math.isclose(x,y*factor,rel_tol=1e-8,abs_tol=1e-5) for x,y in ((a,b),(b,a)))


def operands(seq):
    def key(v):
        if NUMBER.fullmatch(v):
            return numeric(v)
        if v.startswith("const_"):
            return numeric("-1" if v=="const_m1" else v[6:])
        return v.lower()
    return Counter(key(v) for _,a,b in seq for v in (a,b) if v!="none" and not v.startswith("#"))


def classify(key,qa,mode,pred,value,missing):
    labels = set()
    if missing:
        labels.add("retrieval_failure")
    if key in REVIEW:
        labels.add(REVIEW[key][0])
    if value is None:
        labels.add("invalid_answer_format" if mode=="direct" else "invalid_program")
    if scaled(value,qa["exe_ans"],100):
        labels.add("numerical_formatting")
    if any(scaled(value,qa["exe_ans"],n) for n in (1000,10**6,10**9)):
        labels.add("unit_or_scale")
    if pred:
        gold = list(steps(qa["program"]))
        proposed = list(steps(pred))
        x,y = [t[0] for t in gold],[t[0] for t in proposed]
        if len(x)!=len(y):
            labels.add("step_count")
        if Counter(x)!=Counter(y):
            labels.add("wrong_operation")
        elif x!=y:
            labels.add("wrong_operation_order")
        if operands(gold)!=operands(proposed):
            labels.add("wrong_value_selection")
        for (op,a,b),(other,c,d) in zip(gold,proposed):
            if op!=other:
                continue
            if op in ("subtract","divide","exp","greater") and a!=b and (a,b)==(d,c):
                labels.add("operand_order")
            for u,v in ((a,c),(b,d)):
                if u!=v and (u.startswith("#") or v.startswith("#")):
                    labels.add("reference_mismatch")
                if u.rstrip("%")==v.rstrip("%") and u!=v:
                    labels.add("numerical_formatting")
    if not labels-{"retrieval_failure","reference_review","ambiguous_reasoning"}:
        labels.add("unresolved_answer")
    return sorted(labels)


def paired(a,b):
    """The three possible paired score differences give exact bootstrap cell probabilities."""
    if set(a)!=set(b) or not a:
        raise ValueError("unaligned IDs")
    n = len(a)
    pos = sum(a[k] and not b[k] for k in a)
    neg = sum(b[k] and not a[k] for k in a)
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    sample = rng.multinomial(n,np.array([pos,neg,n-pos-neg])/n,size=PLAN["draws"])
    tail = (1-PLAN["confidence"])/2
    ci = np.quantile((sample[:,0]-sample[:,1])*100/n,[tail,1-tail])
    return dict(n=n,first_only=pos,second_only=neg,delta_pp=100*(pos-neg)/n,ci_pp=ci.tolist())


def inputs(split,refs):
    path = CACHE if split=="dev" else Path("experiments/runs/phase6-test-full/answers.jsonl")
    if digest(path)!=read(path.parent/"run.json")["answers_sha256"]:
        raise ValueError("changed baseline")
    cached = index(lines(path),refs)
    lex = OUT/f"tfidf-{split}.jsonl"
    if digest(lex)!=read(OUT/f"tfidf-{split}-run.json")["sha256"]:
        raise ValueError("changed lexical predictions")
    yield "tfidf-finqanet",index(lines(lex),refs),None
    if split=="test":
        yield "bert-finqanet",cached,None
        return
    for name in ("bert","gold"):
        facts = index(lines(ROOT/(name+".jsonl")),refs)
        if digest(ROOT/(name+".jsonl"))!=read(ROOT/"inputs.json")[name]:
            raise ValueError("changed evidence")
        for mode in ("finqanet","direct","program"):
            label = name+"-"+mode
            file = ROOT/("finqanet-"+name)/"predictions.jsonl" if mode=="finqanet" else ROOT/"chat"/(label+".jsonl")
            rows = index(lines(file),refs)
            for k,r in rows.items():
                r["facts"] = facts[k]["facts"]
                if name=="bert":
                    r["ranking"] = cached[k]["ranking"]
            yield label,rows,index(lines(ROOT/"chat"/(label+"-scores.jsonl")),refs)


def analyze(split):
    refs = {r["id"]:r for r in records(BASE,split)}
    summary, scores, errors = {},{},[]
    for label,rows,saved in inputs(split,refs):
        mode = label.split("-")[1]
        correct = {}
        buckets = defaultdict(list)
        counts = Counter()
        for k,ref in refs.items():
            qa = ref["qa"]
            r = rows[k]
            pred = r.get("program")
            value = answer(pred,ref["table"]) if mode=="finqanet" else saved[k]["answer"]
            ok = value is not None and value==qa["exe_ans"]
            if saved and ok!=saved[k]["correct"]:
                raise ValueError(k)
            correct[k] = ok
            for group in dimensions(qa):
                buckets[group].append(ok)
            if ok:
                continue
            missing = set(qa["gold_inds"])-{t[0] for t in r["facts"]}
            if label.startswith("gold") and missing:
                raise ValueError("gold context")
            outside = missing-{t[0] for t in r.get("ranking",[])}
            labels = classify(k,qa,mode,pred,value,missing)
            counts.update(labels)
            errors.append(dict(id=k,system=label,question=qa["question"],labels=labels,
                review=REVIEW.get(k,(None,None))[1],missing=sorted(missing),outside_top5=sorted(outside),
                selected=[t[0] for t in r["facts"]],prediction=pred or r.get("raw"),answer=value,
                expected=qa["exe_ans"],reference=qa["program"],error=saved[k]["error"] if saved else
                ("execution" if value is None else None)))
        scores[label] = correct
        summary[label] = dict(errors=len(refs)-sum(correct.values()),labels=counts,
            groups={g:dict(n=len(v),correct=sum(v),accuracy=sum(v)/len(v)) for g,v in sorted(buckets.items())})
        if label=="tfidf-finqanet":
            expected = read(OUT/f"tfidf-{split}-metrics.json")["correct"]
        elif split=="test":
            expected = read(Path("results/phase6-test/audit.json"))["execution_correct"]
        else:
            expected = read(ROOT/"chat/comparison.json")[label]["correct"]
        if sum(correct.values())!=expected:
            raise ValueError(label)
    pairs = [("bert-finqanet","tfidf-finqanet")]
    if split=="dev":
        pairs += [("gold-"+m,"bert-"+m) for m in ("finqanet","direct","program")]
        pairs += [(n+"-"+a,n+"-"+b) for n in ("bert","gold") for a,b in
                  (("direct","program"),("finqanet","direct"),("finqanet","program"))]
    emit(OUT/f"{split}-errors.jsonl",errors)
    emit(OUT/f"{split}-correct.jsonl",[dict(id=k,**{s:v[k] for s,v in scores.items()}) for k in refs])
    write(OUT/f"{split}-breakdown.json",summary)
    write(OUT/f"{split}-pairs.json",{a+" vs "+b:paired(scores[a],scores[b]) for a,b in pairs})
    print(split,len(errors),"incorrect predictions")


if __name__=="__main__":
    for s in ("dev","test"):
        analyze(s)
    run = manifest()
    run.update(plan=PLAN,numpy=np.__version__,files={str(p):digest(p) for p in chain(
        OUT.glob("*.json*"),ROOT.glob("chat/*.json*"),[CACHE,Path("experiments/runs/phase6-test-full/answers.jsonl"),
        ROOT/"gold.jsonl",ROOT/"bert.jsonl",ROOT/"finqanet-gold/predictions.jsonl",ROOT/"finqanet-bert/predictions.jsonl"])
        if p.name!="analysis.json"})
    write(OUT/"analysis.json",run)

