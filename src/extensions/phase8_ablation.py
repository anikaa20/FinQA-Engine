"""Frozen generator, train-only IDF. Produce predictions before opening scoring references."""
from pathlib import Path
from time import perf_counter
from src.extensions.phase7 import (BASE, CFG, setup, manifest, records, report, page, convert,
    encode, predict, read, write, emit, digest, index, lines, LEX)
from src.reproduction.retrieval import Tfidf
from src.reproduction.phase6 import retrieval
from src.reproduction.executor import steps
from upstream.evaluate import eval_program

OUT = Path("results/phase8")
PLAN = read(Path("configs/extensions/phase8.json"))


def answer(program, table):
    tokens = [v for op,a,b in steps(program) for v in (op+"(",a,b,")")]
    invalid,value = eval_program(tokens+["EOF"],table)
    return None if invalid else value


def infer(split, model, net, tok):
    rows = [report(r) for r in records(BASE,split)]
    examples, outputs = [], []
    start = perf_counter()
    for row in rows:
        ranked = model.rank(row["qa"]["question"],page(row,split))
        item = convert(row,split,[c.candidate_id for c,_ in ranked],BASE)
        examples.append(item)
        outputs.append(dict(id=row["id"],facts=item["facts"],
                            ranking=[[c.candidate_id,c.text] for c,_ in ranked[:5]]))
    if split=="dev":
        traces = index(lines(LEX),[r["id"] for r in outputs])
        for r in outputs:
            if [x[0] for x in r["ranking"]] != [c["candidate_id"] for c in traces[r["id"]]["top_candidates"][:5]]:
                raise ValueError("Phase 3 ranking mismatch")
    features = [encode(r,tok,BASE) for r in examples]
    preds = index(predict(net,features,BASE,"cpu"),[r["id"] for r in outputs])
    for r in outputs:
        r["program"] = preds[r["id"]]["program"]
    path = OUT/f"tfidf-{split}.jsonl"
    emit(path,outputs)
    run = manifest()
    run.update(plan=PLAN,split=split,seconds=perf_counter()-start,sha256=digest(path),
               lexical=read(Path(PLAN["lexical_config"])),
               truncated=sum(len(tok(r["text"],verbose=False)["input_ids"])>BASE["max_length"] for r in examples))
    write(OUT/f"tfidf-{split}-run.json",run)


def score(split):
    refs = {r["id"]:r for r in records(BASE,split)}
    outputs = list(index(lines(OUT/f"tfidf-{split}.jsonl"),refs).values())
    correct = sum(answer(r["program"],refs[r["id"]]["table"])==refs[r["id"]]["qa"]["exe_ans"] for r in outputs)
    stats = dict(correct=correct,count=len(refs),accuracy=correct/len(refs),**retrieval(outputs,refs))
    write(OUT/f"tfidf-{split}-metrics.json",stats)
    print(split,stats,flush=True)
    return stats


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    setup()
    from transformers import BertTokenizerFast, BertModel, BertConfig
    from safetensors.torch import load_model
    from src.reproduction.generator import Generator
    path = Path(CFG["checkpoint"])
    weights = path/"model.safetensors"
    if digest(weights)!=CFG["generator_sha256"] or read(path/"generator.json")!=BASE:
        raise ValueError("generator mismatch")
    tok = BertTokenizerFast.from_pretrained(path,local_files_only=True)
    net = Generator(BertModel(BertConfig.from_pretrained(path),add_pooling_layer=False),BASE)
    load_model(net,str(weights))
    model = Tfidf(read(Path(PLAN["lexical_config"]))["retriever"]["token_pattern"])
    model.fit(c.text for r in records(BASE,"train") for c in page(report(r),"train"))
    infer("dev",model,net,tok)
    lex = score("dev")["accuracy"]
    bert = read(Path("results/phase7/finqanet-bert/metrics.json"))["execution_accuracy"]
    write(OUT/"selection.json",dict(plan=PLAN,dev_bert=bert,dev_tfidf=lex,
        preferred="bert" if bert>=lex else "tfidf",checkpoint=CFG["generator_sha256"]))
    infer("test",model,net,tok)
    score("test")


if __name__=="__main__":
    main()

