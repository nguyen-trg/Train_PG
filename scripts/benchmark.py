#!/usr/bin/env python3
"""Local-only freeze, inference preparation and evaluation entrypoint."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy_gateway.core import ROOT, freeze, prepare, sha256, write_json
from privacy_gateway.prompt_v6 import prepare_v6
from privacy_gateway.evaluation import evaluate


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", default="benchmarks/v1/benchmark.jsonl")
    prep.add_argument("--output", required=True)
    prep.add_argument("--prompt-version", choices=("v1", "v2", "v3", "v4", "v5", "v6a", "v6b"), default="v1")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--source", default="benchmarks/v1/benchmark.jsonl")
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--output", required=True)
    a = p.parse_args()
    if a.command == "freeze":
        result = freeze()
    elif a.command == "prepare":
        result = prepare_v6(ROOT / a.source, ROOT / a.output, a.prompt_version) if a.prompt_version in ("v6a", "v6b") else prepare(ROOT / a.source, ROOT / a.output, a.prompt_version)
    else:
        result = evaluate(ROOT / a.source, Path(a.predictions), Path(a.output))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
