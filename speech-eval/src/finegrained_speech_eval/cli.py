from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .acoustics import analyze_wav
from .io import read_records, write_json, write_jsonl
from .metrics import compute_metrics
from .render import write_confusion_csv, write_confusion_svg


def number(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Speech-emotion metrics and acoustic-evidence audit")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--truth-column", default="true_label")
    parser.add_argument("--prediction-column", default="predicted_label")
    parser.add_argument("--score-column", default="prediction_score")
    parser.add_argument("--audio-column", default="audio_path")
    parser.add_argument("--evidence-column", default="evidence_text")
    parser.add_argument("--evidence-from-audio", action="store_true")
    parser.add_argument("--audit-limit", type=int, default=200)
    args = parser.parse_args()
    records = read_records(args.input)
    if not records:
        raise SystemExit("Input contains no records")
    args.output.mkdir(parents=True, exist_ok=True)
    normalized = []
    for index, record in enumerate(records):
        truth, prediction = str(record.get(args.truth_column, "")).strip(), str(record.get(args.prediction_column, "")).strip()
        if not truth or not prediction:
            raise SystemExit(f"Record {index + 1} lacks {args.truth_column} or {args.prediction_column}")
        item = {"id": record.get(args.id_column, str(index)), "true_label": truth, "predicted_label": prediction,
                "prediction_score": number(record.get(args.score_column)), "correct": truth == prediction,
                "model_evidence": record.get(args.evidence_column, ""), "audio_path": record.get(args.audio_column, "")}
        if args.evidence_from_audio and item["audio_path"]:
            audio = Path(item["audio_path"])
            if not audio.is_absolute(): audio = args.input.parent / audio
            item["acoustic_evidence"] = analyze_wav(audio)
        normalized.append(item)
    metrics = compute_metrics([x["true_label"] for x in normalized], [x["predicted_label"] for x in normalized])
    write_jsonl(args.output / "per_item_predictions.jsonl", normalized)
    write_json(args.output / "metrics.json", metrics)
    write_confusion_csv(args.output / "confusion_matrix.csv", metrics["labels"], metrics["confusion_matrix"])
    write_confusion_svg(args.output / "confusion_matrix.svg", metrics["labels"], metrics["confusion_matrix"])
    def priority(x: dict) -> tuple:
        unavailable = x.get("acoustic_evidence", {}).get("status") == "unavailable"
        # Review audio read failures first, then errors, then the least-confident cases.
        score = x["prediction_score"] if x["prediction_score"] is not None else 1.1
        return (not unavailable, x["correct"], score)
    audit = sorted(normalized, key=priority)[:args.audit_limit]
    write_jsonl(args.output / "acoustic_evidence_audit.jsonl", audit)
    report = f"# 语音情绪评测报告\n\n样本数：{metrics['count']}  \nAccuracy：{metrics['accuracy']:.4f}  \nMacro-F1：{metrics['macro_avg']['f1']:.4f}\n\n"
    report += "| 标签 | Precision | Recall | F1 | Support |\n|---|---:|---:|---:|---:|\n"
    report += "\n".join(f"| {label} | {value['precision']:.4f} | {value['recall']:.4f} | {value['f1']:.4f} | {value['support']} |" for label, value in metrics["per_class"].items())
    report += "\n\n混淆矩阵：`confusion_matrix.svg`（行真实、列预测）。核听清单：`acoustic_evidence_audit.jsonl`。\n"
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {len(normalized)} predictions and evaluation artifacts to {args.output}")


if __name__ == "__main__":
    main()
