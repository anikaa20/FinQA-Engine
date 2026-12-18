"""Run from project root with python -m src.reproduction.phase5."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import random
import sys

from .generator_inputs import convert, encode, page, parse
from .phase1 import COUNTS


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def lines(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def emit(path, rows):
    with path.open("w", encoding="utf8") as stream:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=stream)


def records(cfg, split):
    data = Path("data/official", split+".json").read_bytes()
    if sha256(data).hexdigest() != cfg["splits"][split]:
        raise ValueError("unexpected split hash")
    rows = json.loads(data)
    if len(rows) != COUNTS[split] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("split size or uniqueness")
    return rows


def prepare(cfg, out, tokenizer, split, ranker=None, limit=None, probe=False):
    records_in = records(cfg, split)
    if limit:
        records_in = records_in[:limit]
    traces = {}
    if split == "dev":
        traces = {r["id"]: r for r in lines(Path(cfg["retriever"])/"bert-dev-traces.jsonl")}
        if len(traces) != COUNTS["dev"]:
            raise ValueError("missing dev traces")
    rows, skipped = [], []
    with (out/f"{split}-inputs.jsonl").open("w", encoding="utf8") as inputs:
        for i, record in enumerate(records_in):
            qid = record["id"]
            if split == "dev":
                trace = traces[qid]
                if record["qa"]["question"] != trace["question"]:
                    raise ValueError("dev question mismatch")
                ranked = [x["candidate_id"] for x in trace["top_candidates"]]
            elif probe:
                ranked = []
            else:
                ranked = [c.candidate_id for c, _ in ranker.rank(record["qa"]["question"], page(record, split))]
            try:
                item = convert(record, split, ranked, cfg)
                row = encode(item, tokenizer, cfg)
            except ValueError as exc:
                if split != "train":
                    raise
                skipped.append([qid, str(exc)])
                continue
            print(json.dumps(item), file=inputs)
            rows.append(row)
            if (i+1) % 500 == 0:
                print(split, i+1, flush=True)
    emit(out/f"{split}-features.jsonl", rows)
    write(out/f"{split}-skipped.json", skipped)
    report = dict(total=len(records_in), encoded=len(rows), excluded=dict(Counter(x[1] for x in skipped)))
    print(split, report, flush=True)
    write(out/f"{split}-report.json", report)
    return rows


def predict(model, rows, cfg, device):
    size = cfg["batch_size"]
    return [p for i in range(0, len(rows), size) for p in model.predict(rows[i:i+size], device)]


def evaluate(predictions, references):
    correct = sum(parse(p["program"]) == parse(references[p["id"]]) for p in predictions)
    return correct/len(predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["audit", "smoke", "train", "test"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/reproduction/phase5.json"))
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    out, device = args.out, args.device
    smoke = args.mode == "smoke"
    if args.mode == "test":
        if not args.checkpoint:
            parser.error("test requires --checkpoint")
        cfg = read(args.checkpoint/"generator.json")
    run = Path(cfg["retriever"])
    retriever = run/read(run/"best.json")["checkpoint"]
    manifest = read(run/"artifact-sha256.json")
    for name in ["bert-dev-traces.jsonl", *[k for k in manifest if k.startswith(retriever.name + "/")]]:
        with (run/name).open("rb") as f:
            import hashlib
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != manifest[name] or (name.endswith(".safetensors") and actual != cfg["weights_sha256"]):
            raise ValueError(name)
    os.environ["USE_TF"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if args.text_only:
        import transformers.utils.import_utils as utils
        utils._torchvision_available = False
    import torch
    from transformers import BertTokenizerFast, BertConfig, BertModel
    from safetensors.torch import save_model, load_model
    from .generator import Generator, batch
    from .bert_retriever import BertRanker

    if device == "cpu":
        torch.set_num_threads(4)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    tokenizer = BertTokenizerFast.from_pretrained(args.checkpoint or retriever, local_files_only=True)
    out.mkdir(parents=True, exist_ok=False)
    if smoke:
        cfg.update(epochs=1, batch_size=2, accumulate=1, initialization="retriever encoder, frozen")
    write(out/"run.json", dict(config=cfg, args=vars(args) | {"out":str(out), "config":str(args.config),
          "checkpoint":str(args.checkpoint)}, python=sys.version, device=torch.cuda.get_device_name() if device=="cuda" else "cpu",
          packages=sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())))
    if args.mode == "audit":
        prepare(cfg, out, tokenizer, "train", probe=True)
        prepare(cfg, out, tokenizer, "dev")
        return
    if args.mode == "train":
        encoder = BertModel.from_pretrained(cfg["model"], revision=cfg["revision"],
                                            add_pooling_layer=False, use_safetensors=True)
    ranker = BertRanker.from_checkpoint(retriever, device)
    def restore(path):
        network = Generator(BertModel(BertConfig.from_pretrained(path), add_pooling_layer=False), cfg)
        load_model(network, str(path/"model.safetensors"))
        return network.to(device)
    if args.mode == "test":
        rows = prepare(cfg, out, tokenizer, "test", ranker)
        del ranker
        emit(out/"test-predictions.jsonl", predict(restore(args.checkpoint), rows, cfg, device))
        return
    train = prepare(cfg, out, tokenizer, "train", ranker, 4 if smoke else None)
    dev = prepare(cfg, out, tokenizer, "dev", limit=4 if smoke else None)
    if smoke:
        encoder = ranker.model.bert.requires_grad_(False)
    del ranker
    model = Generator(encoder, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    refs = {r["id"]: r["qa"]["program"] for r in records(cfg, "dev")}
    size, accum = cfg["batch_size"], cfg["accumulate"]
    history, best = [], -1
    checkpoint = out/"best"
    for epoch in range(1, cfg["epochs"]+1):
        model.train()
        random.shuffle(train)
        total = 0
        for start in range(0, len(train), size*accum):
            group = train[start:start+size*accum]
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(group), size):
                part = group[i:i+size]
                loss = model(*batch(part, device, True))
                total += loss.item()*len(part)
                (loss * (len(part)/len(group))).backward()
            opt.step()
        predictions = predict(model, dev, cfg, device)
        score = evaluate(predictions, refs)
        history.append(dict(epoch=epoch, mean_batch_loss=total/len(train), dev_exact_match=score))
        print(history[-1], flush=True)
        write(out/"history.json", history)
        emit(out/f"dev-{epoch:02d}.jsonl", predictions)
        if score > best:
            best = score
            checkpoint.mkdir(exist_ok=True)
            save_model(model, str(checkpoint/"model.safetensors"))
            encoder.config.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write(checkpoint/"generator.json", cfg)
            write(out/"best.json", history[-1])
            emit(out/"dev-predictions.jsonl", predictions)
    del model, encoder, opt
    restored = restore(checkpoint)
    check = predict(restored, dev, cfg, device)
    if check != list(lines(out/"dev-predictions.jsonl")):
        raise RuntimeError("selected checkpoint predictions changed on reload")
    write(out/"reload.json", dict(matched=len(check), mode=args.mode))


if __name__ == "__main__":
    main()
