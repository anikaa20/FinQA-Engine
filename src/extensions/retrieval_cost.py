"""Time full lexical inference and a seeded subset of cached BERT retrieval."""
import json
import math
import random
from time import perf_counter
from pathlib import Path

from src.extensions.phase7 import (BASE, CFG, CACHE, LEX, ROOT, data, read, lines,
    index, digest, manifest, setup, report, page, records, write)
from src.reproduction.bert_retriever import BertRanker
from src.reproduction.retrieval import Tfidf


def main():
    rows = data()
    lexical = index(lines(LEX),rows)
    bert = index(lines(CACHE),rows)
    config = read(Path("configs/reproduction/phase3.json"))
    model = Tfidf(config["retriever"]["token_pattern"])
    model.fit(c.text for r in records(BASE,"train") for c in page(report(r),"train"))
    pages = {k:page(report(r),"dev") for k,r in rows.items()}
    start = perf_counter()
    ranked = {k:[c.candidate_id for c,_ in model.rank(r["qa"]["question"],pages[k])[:5]]
              for k,r in rows.items()}
    elapsed = perf_counter()-start
    result = manifest()
    result["tfidf"] = dict(seconds=elapsed,rank_calls=len(rows),terms=len(model.idf),
        idf_json_bytes=len(json.dumps(model.idf).encode()),api_cost_usd=0,
        matched=sum(ranked[k]==[c["candidate_id"] for c in r["top_candidates"][:5]]
                    for k,r in lexical.items()))
    setup()
    root = Path(BASE["retriever"])
    path = root/read(root/"best.json")["checkpoint"]
    weights = path/"model.safetensors"
    if digest(weights)!=BASE["weights_sha256"]:
        raise ValueError("retriever checkpoint")
    net = BertRanker.from_checkpoint(path,"cpu")
    ids = random.Random(CFG["seed"]).sample(list(rows),10)
    size = net.config["eval_batch_size"]
    start = perf_counter()
    ranked = {k:[c.candidate_id for c,_ in net.rank(rows[k]["qa"]["question"],pages[k])[:5]]
              for k in ids}
    result["bert"] = dict(seconds=perf_counter()-start,ids=ids,rank_calls=len(ids),
        calls=sum(math.ceil(len(pages[k])/size) for k in ids),api_cost_usd=0,
        parameters=sum(p.numel() for p in net.model.parameters()),weight_bytes=weights.stat().st_size,
        matched=sum(ranked[k]==[c[0] for c in bert[k]["ranking"]] for k in ids))
    write(ROOT/"retrieval-cost.json",result)
    print(result["tfidf"],result["bert"])


if __name__=="__main__":
    main()

