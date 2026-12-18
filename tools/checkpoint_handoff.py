# Fingerprint verification and configuration for newly trained checkpoints.
"""Print a new run-specific configuration. Existing published pins are never edited."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind",choices=["retriever","generator"])
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    root = args.directory.resolve().relative_to(Path.cwd().resolve())
    if args.kind=="retriever":
        config = json.loads(Path("configs/reproduction/generator.json").read_bytes())
        best = root/json.loads((root/"best.json").read_bytes())["checkpoint"]
        config.update(retriever=root.as_posix(),weights_sha256=sha(best/"model.safetensors"))
        files = [root/"bert-dev-traces.jsonl",*sorted(best.iterdir())]
        hashes = {p.relative_to(root).as_posix():sha(p) for p in files if p.is_file()}
        manifest = root/"artifact-sha256.json"
        if manifest.exists():
            saved = json.loads(manifest.read_bytes())
            if any(saved.get(k)!=v for k,v in hashes.items()):
                raise ValueError("Existing retriever manifest differs")
        else:
            with manifest.open("x",encoding="utf8") as f:
                json.dump(hashes,f,indent=2)
    else:
        config = json.loads(Path("configs/extensions/comparison.json").read_bytes())
        if json.loads((root/"generator.json").read_bytes())!=json.loads(Path("configs/reproduction/generator.json").read_bytes()):
            raise ValueError("Generator does not match the active generator configuration")
        config.update(checkpoint=root.as_posix(),generator_sha256=sha(root/"model.safetensors"))
    if args.output.resolve().is_relative_to(Path("configs").resolve()):
        raise ValueError("Write the proposed configuration outside configs for review")
    with args.output.open("x",encoding="utf8") as f:
        json.dump(config,f,indent=2)
    print(args.output)


if __name__=="__main__":
    main()
