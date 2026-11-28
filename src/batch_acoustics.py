"""Extract acoustic evidence for the official manifest, once per sample."""
import argparse
import csv
from pathlib import Path

from evaluate import read_manifest
from extract_acoustics import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "audio", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    samples = read_manifest(args.manifest, args.audio)
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        counts = {row["sample_id"]: int(row["syllables"]) for row in csv.DictReader(stream)
                  if row.get("syllables", "").strip()}
    if any(n < 1 for n in counts.values()):
        parser.error("syllables must be a positive verified count or empty")
    for sample in samples:
        sid = sample["sample_id"]
        extract(args.audio / sample["filename"], args.output / sid, counts.get(sid))


if __name__ == "__main__":
    main()
