"""Expose the most recent training result. A terminal predecessor schedules no training action."""

import json
import shutil
import sys
from pathlib import Path


def advance(before, chunk, out):
    out.mkdir(exist_ok=True)
    if not (chunk / "record.json").is_file():
        row = json.loads((before / "record.json").read_bytes())
        if "resume" in row or (row["status"] == "ok" and "artifact" not in row):
            raise ValueError("missing continuation for unfinished fit")
        shutil.copyfile(before / "record.json", out / "record.json")
        if "artifact" in row:
            shutil.copyfile(before / "weights.pt", out / "weights.pt")
        return
    row = json.loads((chunk / "record.json").read_bytes())
    payload = chunk / "payload.pt"
    if row["status"] == "ok":
        if ("resume" in row) == ("artifact" in row):
            raise ValueError("expected exactly one checkpoint")
        name = "resume.pt" if "resume" in row else "weights.pt"
        shutil.copyfile(payload, out / name)
    elif payload.stat().st_size:
        raise ValueError("failed training produced a checkpoint")
    shutil.copyfile(chunk / "record.json", out / "record.json")


if __name__ == "__main__":
    advance(*(Path(arg) for arg in sys.argv[1:]))
