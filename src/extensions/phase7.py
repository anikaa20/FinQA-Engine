"""Dev-only evidence preparation, generator and retrieval controls."""
import math
import os
import platform
import sys
from importlib import metadata
from pathlib import Path
from time import perf_counter

from src.reproduction.phase6 import (CONFIG, digest, index, read, write, lines, emit,
    records, report, retrieval, convert, page, encode, predict, execute, score)

CFG = read(Path("configs/extensions/phase7.json"))
BASE = read(CONFIG)
ROOT = Path("results/phase7")
CACHE = Path("experiments/runs/phase6-dev/answers.jsonl")
LEX = Path("results/phase3-dev-traces.jsonl")


def data():
    if CFG["split"] != "dev":
        raise ValueError("development only")
    return {r["id"]:r for r in records(BASE, "dev")}


def manifest():
    return dict(config=CFG, baseline=BASE, command=sys.argv, python=sys.version,
        hardware=platform.processor(), platform=platform.platform(), device="cpu",
        packages={k:metadata.version(k) for k in ["torch","transformers","safetensors","sympy","tokenizers"]},
        sources={str(p):digest(p) for p in [*Path("src").glob("*/*.py"), Path("upstream/evaluate.py")]})


def setup():
    import torch
    import transformers.utils.import_utils as utils
    utils._torchvision_available = False
    torch.set_num_threads(CFG["threads"])
    torch.manual_seed(CFG["seed"])
    torch.use_deterministic_algorithms(True)
    return torch


def context(row, keys):
    cfg = dict(BASE, facts=len(keys), word_budget=10**9)
    example = convert(report(row), "dev", keys, cfg)
    if set(keys) != {k for k,_ in example["facts"]}:
        raise ValueError("unmapped evidence")
    return example


def prepare():
    gold = data()
    if digest(CACHE) != read(CACHE.parent/"run.json")["answers_sha256"]:
        raise ValueError("changed cache")
    bert = index(lines(CACHE), gold)
    lex = index(lines(LEX), gold)
    result = manifest()
    result.update(inputs={str(p):digest(p) for p in (CACHE,LEX)}, count=len(gold))
    result["retrieval"] = {"bert":retrieval(list(bert.values()), gold),
        "tfidf":retrieval([dict(id=k, ranking=[[c["candidate_id"],c["text"]]
            for c in r["top_candidates"][:5]]) for k,r in lex.items()], gold)}
    for name in CFG["conditions"]:
        rows = []
        for k,r in gold.items():
            keys = list(r["qa"]["gold_inds"]) if name=="gold" else [x[0] for x in bert[k]["facts"]]
            ex = context(r, keys)
            if name=="bert" and ([list(x) for x in ex["facts"]] != bert[k]["facts"]
                                  or ex["question"] != bert[k]["question"]):
                raise ValueError(k)
            rows.append({field:ex[field] for field in ("id","question","facts")})
        path = ROOT/(name+".jsonl")
        emit(path, rows)
        result[name] = digest(path)
    write(ROOT/"inputs.json",result)
    print(result["retrieval"])


def evidence(name):
    path = ROOT/(name+".jsonl")
    if digest(path) != read(ROOT/"inputs.json")[name]:
        raise ValueError("changed evidence")
    return list(lines(path))


def generator():
    torch = setup()
    from transformers import BertTokenizerFast, BertModel, BertConfig
    from safetensors.torch import load_model
    from src.reproduction.generator import Generator
    path = Path(CFG["checkpoint"])
    weights = path/"model.safetensors"
    if digest(weights)!=CFG["generator_sha256"] or read(path/"generator.json")!=BASE:
        raise ValueError("checkpoint")
    tok = BertTokenizerFast.from_pretrained(path, local_files_only=True)
    net = Generator(BertModel(BertConfig.from_pretrained(path),add_pooling_layer=False),BASE)
    load_model(net,str(weights))
    gold = data()
    for name in ["gold","bert"]:
        examples = []
        for p in evidence(name):
            ex = context(gold[p["id"]], [k for k,_ in p["facts"]])
            examples.append(ex)
        features = [encode(r,tok,BASE) for r in examples]
        start = perf_counter()
        predictions = predict(net,features,BASE,"cpu")
        elapsed = perf_counter()-start
        out = ROOT/("finqanet-"+name)
        out.mkdir(exist_ok=True)
        index(predictions,gold)
        for r in predictions:
            r["execution"] = execute(r["program"],gold[r["id"]]["table"])
        emit(out/"predictions.jsonl",predictions)
        run = manifest()
        run.update(seconds=elapsed, calls=math.ceil(len(features)/BASE["batch_size"]),
            parameters=sum(p.numel() for p in net.parameters()), weight_bytes=weights.stat().st_size,
            evidence=digest(ROOT/(name+".jsonl")),api_cost_usd=0,
            truncated=[r["id"] for r in examples if len(tok(r["text"],verbose=False)["input_ids"])>512])
        if name=="bert":
            cache = index(lines(CACHE),gold)
            run["matching_cached_programs"] = sum(r["program"]==cache[r["id"]]["program"] for r in predictions)
        write(out/"run.json",run)
        metrics = score(predictions,gold,out)
        write(out/"metrics.json",metrics)
        print(name, metrics,flush=True)


def semantic():
    torch = setup()
    from transformers import AutoTokenizer, AutoModel
    path = Path.home()/".cache/huggingface/hub"/("models--"+CFG["encoder"].replace("/","--"))/"snapshots"/CFG["revision"]
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    net = AutoModel.from_pretrained(path,local_files_only=True).eval()
    gold = data()
    pages = {k:page(report(r),"dev") for k,r in gold.items()}
    questions = {k:r["qa"]["question"] for k,r in gold.items()}
    texts = sorted(set(questions.values()) | {c.text for rows in pages.values() for c in rows},
                   key=lambda s:(len(s),s))
    vectors = {}
    start = perf_counter()
    size = CFG["batch"]
    with torch.inference_mode():
        for i in range(0,len(texts),size):
            batch = texts[i:i+size]
            x = tok(batch,padding=True,truncation=True,max_length=256,return_tensors="pt")
            states = net(**x).last_hidden_state
            mask = x.attention_mask.unsqueeze(-1)
            emb = torch.nn.functional.normalize((states*mask).sum(1)/mask.sum(1),dim=1)
            vectors.update(zip(batch,emb))
        rows = []
        for k,candidates in pages.items():
            scores = torch.stack([vectors[c.text] for c in candidates]) @ vectors[questions[k]]
            order = sorted(range(len(candidates)), key=lambda j:-scores[j].item())[:5]
            rows.append(dict(id=k,ranking=[[candidates[j].candidate_id,candidates[j].text] for j in order]))
    run = manifest()
    run.update(seconds=perf_counter()-start,calls=math.ceil(len(texts)/size),api_cost_usd=0,
        parameters=sum(p.numel() for p in net.parameters()),weight_bytes=(path/"model.safetensors").stat().st_size,
        files={p.name:digest(p) for p in path.iterdir() if p.is_file()},metrics=retrieval(rows,gold))
    emit(ROOT/"semantic.jsonl",rows)
    write(ROOT/"semantic.json",run)
    print(run["metrics"])


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"generator":generator,"semantic":semantic}[sys.argv[1]]()

