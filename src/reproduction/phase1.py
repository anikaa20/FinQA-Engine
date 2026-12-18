"""Audit official FinQA splits and capture experiment provenance."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from uuid import uuid4


COUNTS = {"train": 6251, "dev": 883, "test": 1147}
OFFICIAL_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
EXAMPLE_ID = re.compile(r"(.+\.pdf)-\d+")


def probe(*command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    return {"exit_code": result.returncode, "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()}


def hardware():
    info = {
        "os": platform.platform(), "architecture": platform.machine(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "nvidia_smi": probe("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv"),
    }
    if os.name == "nt":
        import ctypes

        memory = (ctypes.c_ulonglong * 8)()
        memory[0] = 64
        info["ram_bytes"] = (memory[1] if ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(memory)) else None)
        info["display_devices"] = probe("pnputil", "/enum-devices", "/class",
                                        "Display", "/connected")
    elif hasattr(os, "sysconf"):
        try:
            info["ram_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError):
            info["ram_bytes"] = None
    return info


def audit(directory, checkout):
    summary = {}
    seen_reports = set()
    for split, count in COUNTS.items():
        path = directory / f"{split}.json"
        raw = path.read_bytes()
        original = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{OFFICIAL_COMMIT}:dataset/{path.name}"]
        )
        if raw != original:
            raise ValueError(f"{path} differs from the pinned official release")
        rows = json.loads(raw)
        if len(rows) != count:
            raise ValueError(f"{path}: expected {count} examples, got {len(rows)}")
        ids = set()
        reports = set()
        for row in rows:
            example = row["id"]
            match = EXAMPLE_ID.fullmatch(example)
            if not match or example in ids:
                raise ValueError(f"{path}: unexpected or duplicate ID {example!r}")
            ids.add(example)
            reports.add(match[1])
        if reports & seen_reports:
            raise ValueError(f"{path}: report-page IDs overlap an earlier split")
        seen_reports.update(reports)
        summary[split] = {"examples": count, "report_pages": len(reports),
                          "sha256": hashlib.sha256(raw).hexdigest()}
    return summary


def artifacts(paths):
    entries = []
    for path in paths:
        with path.open("rb") as file:
            entries.append({"path": str(path.resolve()),
                            "sha256": hashlib.file_digest(file, "sha256").hexdigest()})
    return entries


def record(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if type(config.get("seed")) is not int:
        raise ValueError("Configuration must contain an integer seed")
    now = datetime.now(timezone.utc)
    manifest = {
        "created_utc": now.isoformat(),
        "config": config,
        "config_file": artifacts([args.config])[0],
        "python": platform.python_version(),
        "packages": sorted(f"{dist.metadata['Name']}=={dist.version}"
                           for dist in distributions()),
        "project_git": probe("git", "rev-parse", "HEAD"),
        "hardware": hardware(),
        "data_audit": artifacts([args.audit]) if args.audit else [],
        "checkpoints": artifacts(args.checkpoint),
        "outputs": artifacts(args.output),
    }
    destination = args.runs / f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    destination.mkdir(parents=True)
    path = destination / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware")
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("--data", type=Path, default=Path("data/official"))
    audit_parser.add_argument("--checkout", type=Path, default=Path("upstream/finqa"))
    record_parser = commands.add_parser("record")
    record_parser.add_argument("config", type=Path)
    record_parser.add_argument("--runs", type=Path, default=Path("experiments/runs"))
    record_parser.add_argument("--audit", type=Path)
    record_parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    record_parser.add_argument("--output", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        if args.command == "audit":
            print(json.dumps(audit(args.data, args.checkout), indent=2))
        elif args.command == "record":
            print(record(args))
        else:
            print(json.dumps(hardware(), indent=2))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
