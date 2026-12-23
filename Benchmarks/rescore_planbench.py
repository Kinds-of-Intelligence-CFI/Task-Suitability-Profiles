"""Audit Inspect PlanBench files offline. Keep the original data unchanged.

python -m Benchmarks.rescore_planbench path/to/run.eval --output replay.csv
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import zipfile

from .planbench_scoring import Result, assess


def records(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            model = json.loads(archive.read("header.json"))["eval"]["model"]
            for name in archive.namelist():
                if name.startswith("samples/") and name.endswith(".json"):
                    yield model, json.loads(archive.read(name))
    else:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for sample in data["samples"]:
            yield data["eval"]["model"], sample


def resolve(sample, value):
    if isinstance(value, str) and value.startswith("attachment://"):
        return sample.get("attachments", {}).get(value.split("://", 1)[1])
    return value


def submission(sample):
    """Use the submitted answer, never the grader's translation or reasoning."""
    if sample.get("error"):
        return None
    choices = (sample.get("output") or {}).get("choices", [])
    if len(choices) != 1:
        return None
    msg = choices[0]["message"]
    calls = msg.get("tool_calls") or []
    if calls:
        if len(calls) != 1 or calls[0]["function"] != "submit":
            return None
        return resolve(sample, calls[0]["arguments"].get("answer"))
    value = resolve(sample, msg.get("content"))
    if isinstance(value, list):
        texts = [resolve(sample, part.get("text")) for part in value if part.get("type") == "text"]
        return "\n".join(texts) if all(isinstance(t, str) for t in texts) else None
    return value


def rescore(sample):
    prompt = resolve(sample, sample.get("input"))
    target = resolve(sample, sample.get("target"))
    if not isinstance(prompt, str) or not isinstance(target, (str, list)):
        return Result(None, "Missing or unsupported log fields")
    if isinstance(target, list):
        if not all(isinstance(t, str) for t in target):
            return Result(None, "Unsupported reference")
        target = "".join(target)
    return assess(str(sample["id"]), prompt, submission(sample), target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.logs:
        for model, sample in records(path):
            result = rescore(sample)
            scores = sample.get("scores") or {}
            old = scores.get("ppdl_extractor_scorer") or scores.get("planbench_scorer") or {}
            rows.append((path.name, model, sample["id"], sample.get("epoch", 1),
                         old.get("value"), result.value, result.reason))
    if not rows:
        parser.error("No samples found")
    with args.output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["log", "model", "sample_id", "epoch", "original", "replay", "reason"])
        writer.writerows(rows)
    counts = Counter(row[-2] for row in rows)
    print(f"{len(rows)} samples: {counts[1]} correct, {counts[0]} incorrect, {counts[None]} review")


if __name__ == "__main__":
    main()
