"""Verify the Kaggle export and replay the frozen dev scorer without changing the raw results."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.extensions.compare import ROOT, compare, data, digest, evaluate_one, lines, read, write


def check(condition, folder, refs):
    counts = Counter()
    for r in lines(folder/f"{condition}-program.jsonl"):
        raw = r["raw"].strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```",raw,re.I|re.S)
        if not fence:
            counts["outside_single_fence"] += 1
            continue
        body = fence[1]
        try:
            obj = json.loads(body)
        except ValueError:
            counts["invalid_json"] += 1
            continue
        if not isinstance(obj,dict) or set(obj)!={"steps"}:
            counts["different_top_level_schema"] += 1
        else:
            counts["steps_only"] += 1
        ref = refs[r["id"]]
        res = evaluate_one(body,"program",ref["table"])
        if res["error"] is None:
            counts["executable_after_unwrap"] += 1
            counts["correct_after_unwrap"] += int(res["answer"]==ref["qa"]["exe_ans"])
    return dict(counts)


def audit():
    archive = Path("transfer/phase7-results.zip")
    target = ROOT/"chat"
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        hashes = json.loads(z.read("chat/hashes.json"))
        allowed = {"run.json","comparison.json","report.md"}
        for name in ["bert","gold"]:
            allowed.update(f"{name}-{m}-scores.jsonl" for m in ["direct","program","finqanet"])
            allowed.update(f"{name}-{m}.jsonl" for m in ["direct","program"])
        if set(hashes)!=allowed or sorted(z.namelist())!=sorted("chat/"+p for p in allowed|{"hashes.json"}):
            raise ValueError("archive file list")
        stage = Path(tmp)
        for name,expected in hashes.items():
            content = z.read("chat/"+name)
            if hashlib.sha256(content).hexdigest()!=expected:
                raise ValueError(name)
            (stage/name).write_bytes(content)
        run = read(stage/"run.json")
        for src in ("src/extensions/compare.py","src/reproduction/executor.py","upstream/evaluate.py"):
            if digest(Path(src))!=run["sources"][src]:
                raise ValueError(src)
        saved = read(stage/"comparison.json")
        compare(stage,0)
        if read(stage/"comparison.json")!=saved:
            raise ValueError("score mismatch")
        for name in allowed:
            if name.endswith("-scores.jsonl") and list(lines(stage/name))!=list(map(json.loads,z.read("chat/"+name).splitlines())):
                raise ValueError(name)
        refs = data()
        info = dict(archive_sha256=digest(archive),verified_files=len(hashes),matched_score_rows=6*len(refs),
                    calls=sum(v.get("calls",0) for v in saved.values()),
                    seconds=sum(v.get("seconds",0) for v in saved.values()),
                    token_limit={k:sum(r["output_tokens"]==256 for r in lines(stage/(k+".jsonl")))
                                 for k in saved if "calls" in saved[k]},
                    fence_diagnostic={n:check(n,stage,refs) for n in ("bert","gold")})
        target.mkdir(exist_ok=True)
        for name in allowed|{"hashes.json"}:
            path=target/name
            content=z.read("chat/"+name)
            if path.exists() and path.read_bytes()!=content:
                raise ValueError("existing output differs: "+name)
            path.write_bytes(content)
        write(ROOT/"audit.json",info)
        print(info)


if __name__=="__main__":
    audit()

