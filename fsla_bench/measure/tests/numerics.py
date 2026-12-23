"""Run the same oracle cases as the device tiers and retain negative numerical results."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import pytest
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["fla", "fa4"])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    bundle = json.loads(Path("measure/bundle.bundle.json").read_text())
    suite = "test_linear_device" if args.family == "fla" else "test_forward_attention"
    selection = [] if args.family == "fla" else ["-m", "kernel"]
    with tempfile.TemporaryDirectory() as directory:
        os.environ["TEST_UNDECLARED_OUTPUTS_DIR"] = directory
        code = pytest.main(["-q", "-p", "no:cacheprovider", f"fsla_bench/measure/tests/{suite}.py", *selection])
        if code not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            raise SystemExit(code)
        cases = {p.stem: json.loads(p.read_text()) for p in sorted(Path(directory).glob("*.json"))}
    complete = code == 0 and len(cases) == (12 if args.family == "fla" else 14)
    report = {"schema": "forward-numerics/v1", "family": args.family,
              "bundle": {k: bundle[k] for k in ("digest", "environment")}, "complete": complete,
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cases": cases}
    args.json.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
