"""Create a balanced CREMA-D manifest for the benchmark scorer.

The official benchmark layout is 120 clips: 20 per emotion.  For emotions with
intensity annotations, it selects 8 ``XX`` and 4 each of ``LO``, ``MD``, and
``HI``; neutral clips are all ``XX``.  Selection is reproducible and spread
across the available recordings.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path


PATTERN = re.compile(
    r"^(?P<actor>\d+)_(?P<text>[A-Z]{3})_"
    r"(?P<emotion>ANG|DIS|FEA|HAP|NEU|SAD)_(?P<intensity>XX|LO|MD|HI)\.wav$",
    re.IGNORECASE,
)
LABELS = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
INTENSITIES = {"LO": "Low", "MD": "Medium", "HI": "High", "XX": "Unspecified"}
QUOTAS = {
    "ANG": {"XX": 8, "LO": 4, "MD": 4, "HI": 4},
    "DIS": {"XX": 8, "LO": 4, "MD": 4, "HI": 4},
    "FEA": {"XX": 8, "LO": 4, "MD": 4, "HI": 4},
    "HAP": {"XX": 8, "LO": 4, "MD": 4, "HI": 4},
    "NEU": {"XX": 20},
    "SAD": {"XX": 8, "LO": 4, "MD": 4, "HI": 4},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a balanced 120-item CREMA-D manifest.")
    parser.add_argument("--audio-dir", type=Path, default=Path(r"E:\datasets\CREMA-D\AudioWAV"))
    parser.add_argument("--output", type=Path, default=Path("manifest.csv"))
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    groups: dict[tuple[str, str], list[tuple[Path, re.Match[str]]]] = defaultdict(list)
    for wav in args.audio_dir.glob("*.wav"):
        match = PATTERN.match(wav.name)
        if match:
            groups[(match["emotion"].upper(), match["intensity"].upper())].append((wav, match))

    rng = random.Random(args.seed)
    chosen: list[tuple[Path, re.Match[str]]] = []
    for emotion, quotas in QUOTAS.items():
        for intensity, quota in quotas.items():
            candidates = sorted(groups[(emotion, intensity)], key=lambda item: item[0].name)
            if len(candidates) < quota:
                raise SystemExit(f"Need {quota} {emotion}/{intensity} files, found {len(candidates)}")
            rng.shuffle(candidates)
            chosen.extend(candidates[:quota])

    chosen.sort(key=lambda item: (LABELS[item[1]["emotion"].upper()], item[0].name))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "audio_path", "true_label", "intensity", "text_id"])
        writer.writeheader()
        for wav, match in chosen:
            emotion, intensity = match["emotion"].upper(), match["intensity"].upper()
            writer.writerow({
                "sample_id": wav.stem,
                "audio_path": wav.resolve().as_posix(),
                "true_label": LABELS[emotion],
                "intensity": INTENSITIES[intensity],
                "text_id": match["text"].upper(),
            })
    print(f"Wrote {len(chosen)} samples to {args.output.resolve()}")


if __name__ == "__main__":
    main()
