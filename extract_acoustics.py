"""Export time-local acoustic measurements from one recording."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import parselmouth


def write_table(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def extract(wav, output, syllables):
    output.mkdir(parents=True, exist_ok=True)
    sound = parselmouth.Sound(str(wav)).convert_to_mono()
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=65, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]
    write_table(output / "pitch.csv", ["time_s", "f0_hz"],
                ((t, f or "") for t, f in zip(pitch.xs(), f0)))

    mfcc = sound.to_mfcc(number_of_coefficients=13, window_length=0.025, time_step=0.01)
    write_table(output / "mfcc.csv", ["time_s", *(f"c{i}" for i in range(14))],
                ((t, *row) for t, row in zip(mfcc.xs(), mfcc.to_array().T)))

    samples = sound.values[0]
    sr = sound.sampling_frequency
    width = round(0.02 * sr)
    starts = np.arange(0, len(samples), width)
    ends = np.minimum(starts + width, len(samples))
    rms = np.array([np.sqrt(np.mean(samples[a:b] ** 2)) for a, b in zip(starts, ends)])
    active = (rms > 0) & (rms >= rms.max() * 10 ** (-30 / 20))
    write_table(output / "rms.csv", ["start_s", "end_s", "rms", "above_threshold"],
                zip(starts / sr, ends / sr, rms, active))
    edges = np.flatnonzero(np.diff(np.r_[False, ~active, False].astype(int)))
    pauses = [(starts[a] / sr, ends[b-1] / sr) for a, b in edges.reshape(-1, 2)
              if a > 0 and b < len(rms) and (ends[b-1] - starts[a]) / sr >= 0.16]
    span = (ends[active][-1] - starts[active][0]) / sr if active.any() else 0
    net = span - sum(b-a for a, b in pauses)
    result = dict(duration_s=sound.duration, active_span_s=span,
                  internal_quiet_intervals_s=pauses, span_without_internal_quiet_s=net,
                  f0_median_hz=float(np.median(f0[f0 > 0])) if np.any(f0 > 0) else None,
                  syllables=syllables)
    if syllables is not None and span and net > 0:
        result.update(syllables_per_s=syllables/span, syllables_per_s_excluding_pauses=syllables/net)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--syllables", type=int, help="Count verified for this utterance")
    args = parser.parse_args()
    if args.syllables is not None and args.syllables < 1:
        parser.error("syllables must be positive")
    print(extract(args.wav, args.output, args.syllables))
