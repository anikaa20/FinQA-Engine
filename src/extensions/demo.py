"""Development-only reviewer tools. No writes to benchmark artifacts."""
import os
from pathlib import Path
from types import SimpleNamespace
from threading import Lock

from src.extensions.compare import prompt, evaluate_one
from src.extensions.phase7 import (BASE, CFG, ROOT, CACHE, data, digest, index, lines,
                                   read, report, setup, execute)
from src.extensions.phase8_ablation import answer
from src.reproduction.phase6 import infer

CHAT = ROOT/"chat"
LOCK = Lock()
DEFAULT = "ETR/2017/page_26.pdf-4"


def checked(path, expected, refs):
    if digest(path) != expected:
        raise ValueError(f"Fingerprint mismatch for {path}")
    return index(lines(path),refs)


def load():
    refs = data()
    saved = checked(CACHE,read(CACHE.parent/"run.json")["answers_sha256"],refs)
    evidence = checked(ROOT/"bert.jsonl",read(CHAT/"run.json")["evidence"]["bert"],refs)
    hashes = read(CHAT/"hashes.json")
    raw = {}
    for mode in ("direct","program"):
        name = f"bert-{mode}.jsonl"
        raw[mode] = checked(CHAT/name,hashes[name],refs)
    for k,r in saved.items():
        if (r["question"]!=refs[k]["qa"]["question"] or
            evidence[k]!=dict(id=k,question=r["question"],facts=r["facts"])):
            raise ValueError(f"Evidence mismatch for {k}")
    return refs,saved,raw


def finqa(row,table):
    program = row["program"]
    result = execute(program,table)
    official = answer(program,table)
    return dict(program=program,execution=result,answer=official,
                error="Official execution failed" if official is None else None)


def live_finqa(row):
    args = SimpleNamespace(checkpoint=Path(CFG["checkpoint"]),device="cpu",
        split="dev",live=True,text_only=True,predictions=None,mode="infer",smoke=False)
    if digest(args.checkpoint/"model.safetensors")!=CFG["generator_sha256"]:
        raise ValueError("Unexpected generator checkpoint")
    with LOCK:
        return infer(args,BASE,[report(row)],{})[0]


def qwen_path():
    override = os.getenv("FINQA_QWEN_DIR")
    snapshot = Path(read(CHAT/"run.json")["model"]).name
    path = Path(override) if override else Path.home()/".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots"/snapshot
    return path if (path/"model.safetensors").is_file() else None


def load_qwen(path):
    torch = setup()
    from transformers import AutoModelForCausalLM,AutoTokenizer
    for name,sha in read(CHAT/"run.json")["files"].items():
        if name.endswith((".safetensors",".json",".txt",".jinja")) and digest(path/name)!=sha:
            raise ValueError(f"Qwen snapshot mismatch for {name}")
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32)
    return torch,tok,net.eval()


def live_qwen(resources,evidence,mode):
    torch,tok,net = resources
    with LOCK, torch.inference_mode():
        ids = tok.apply_chat_template([dict(role="user",content=prompt(evidence,mode))],
                    add_generation_prompt=True,return_tensors="pt")
        out = net.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,num_beams=1,
                    max_new_tokens=CFG["max_new_tokens"],
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        return tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)


def comparison(ref,baseline,mode,raw):
    return finqa(baseline,ref["table"]),evaluate_one(raw,mode,ref["table"])

