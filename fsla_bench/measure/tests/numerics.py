"""Run the same oracle cases as the device tiers and retain negative numerical results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from fsla_devtools.compare.evidence import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["fla", "fa4"])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    suite = "test_linear_device" if args.family == "fla" else "test_forward_attention"
    selection = [] if args.family == "fla" else ["-m", "kernel"]
    data = collect([f"fsla_bench/measure/tests/{suite}.py", *selection])
    report = {"schema": "forward-numerics/v1", "family": args.family,
              "bundle": {k: bundle[k] for k in ("digest", "environment")},
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              **data}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
