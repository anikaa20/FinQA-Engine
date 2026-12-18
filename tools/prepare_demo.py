# Pinned dataset and evaluator setup for the Streamlit application.
"""Fetch missing public inputs from a pinned revision. Never replace existing data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

REV = "0f16e2867befa6840783e58be38c9efb9229d742"
BASE = f"https://raw.githubusercontent.com/czyssrs/FinQA/{REV}/"


def fetch(name):
    if (Path("upstream/finqa")/".git").exists():
        return subprocess.check_output(["git","-C","upstream/finqa","show",REV+":"+name])
    with urlopen(BASE+name,timeout=120) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="also fetch train and test for reproduction")
    args = parser.parse_args()
    expected = json.loads(Path("configs/reproduction/generator.json").read_bytes())["splits"]
    for split in expected if args.all else ["dev"]:
        path = Path("data/official")/(split+".json")
        content = path.read_bytes() if path.exists() else fetch("dataset/"+path.name)
        if sha256(content).hexdigest()!=expected[split]:
            raise ValueError(f"{path} differs from the recorded split. No replacement written.")
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
        print("Verified",path)
    evaluator = Path("upstream/evaluate.py")
    if not evaluator.exists():
        src = fetch("code/evaluate/evaluate.py")
        compile(src,str(evaluator),"exec")
        evaluator.parent.mkdir(exist_ok=True)
        with evaluator.open("xb") as f:
            f.write(src)
    print("Evaluator SHA-256",sha256(evaluator.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
