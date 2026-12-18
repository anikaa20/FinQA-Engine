"""Build a generation-only archive without dev answers, programs, or test data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from src.extensions.phase7 import ROOT, digest, evidence


def pack():
    paths = [Path(p) for p in (
        "environments/phase7.txt","configs/extensions/phase7.json","configs/reproduction/phase5.json",
        "upstream/evaluate.py","src/extensions/compare.py","src/extensions/phase7.py",
        "tests/phase7_smoke.py","docs/phase7-comparison.md")]
    paths += [Path("src/reproduction")/(name+".py") for name in
              ("phase1","phase5","phase6","retrieval","generator_inputs","executor")]
    paths += [ROOT/p for p in ("inputs.json","gold.jsonl","bert.jsonl")]
    out = Path("transfer/phase7-generation.zip")
    for name in ("bert","gold"):
        if len(evidence(name))!=883:
            raise ValueError("evidence coverage")
    with ZipFile(out,"w",ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p,p.as_posix())
    with ZipFile(out) as z:
        if z.testzip() or any(digest(p)!=__import__("hashlib").sha256(z.read(p.as_posix())).hexdigest()
                              for p in paths):
            raise ValueError("archive verification")
    print(out,digest(out))


if __name__=="__main__":
    pack()

