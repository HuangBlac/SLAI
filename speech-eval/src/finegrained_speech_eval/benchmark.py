"""Reproducible four-model benchmark for the task specification.

Model inference is intentionally separated from scoring: each configured runtime writes
one JSON object per sample, and this module normalizes every response (including errors).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .io import read_records, write_json, write_jsonl
from .metrics import compute_metrics
from .render import write_confusion_csv, write_confusion_svg

EMOTIONS = ("anger", "disgust", "fear", "happy", "neutral", "sad")
MODELS = ("Qwen2.5-Omni-7B", "MiniCPM-o 2.6", "GPT-Audio-1.5", "Gemini 3.8 Flash")


def as_float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = math.ceil(p * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def normalize_prediction(record: dict[str, Any], manifest: dict[str, dict[str, Any]], model: str) -> dict[str, Any]:
    sample_id = str(record.get("sample_id", "")).strip()
    base = manifest.get(sample_id, {})
    declared_status = str(record.get("status", "ok")).lower()
    emotion = str(record.get("emotion", "")).lower().strip()
    valid = declared_status == "ok" and emotion in EMOTIONS
    return {
        "sample_id": sample_id, "model": model, "audio_path": base.get("audio_path", ""),
        "true_label": base.get("true_label", ""), "intensity": base.get("intensity", "Unspecified") or "Unspecified",
        "text_id": base.get("text_id", base.get("sentence_id", "")), "emotion": emotion if valid else "__invalid__",
        "evidence": record.get("evidence", ""), "confidence": as_float(record.get("confidence")),
        "valid_json": valid, "status": "ok" if valid else declared_status if declared_status != "ok" else "invalid_json_or_label",
        "failure_reason": record.get("failure_reason", "") if not valid else "", "latency_ms": as_float(record.get("latency_ms")),
        "cost_usd": as_float(record.get("cost_usd")), "model_version": record.get("model_version", ""),
        "parameters": record.get("parameters", {}), "raw_output": record.get("raw_output", record),
    }


def validate_manifest(records: list[dict[str, Any]], strict: bool) -> dict[str, dict[str, Any]]:
    result = {str(x.get("sample_id", "")).strip(): x for x in records}
    if "" in result or len(result) != len(records):
        raise ValueError("Manifest sample_id must be present and unique")
    missing = [x["sample_id"] for x in records if str(x.get("true_label", "")).strip() not in EMOTIONS]
    if missing:
        raise ValueError(f"Manifest contains invalid true_label, e.g. {missing[0]}")
    if strict:
        counts = {label: sum(x["true_label"] == label for x in records) for label in EMOTIONS}
        if len(records) != 120 or any(count != 20 for count in counts.values()):
            raise ValueError(f"Task mode requires exactly 120 samples and 20 per class; got {len(records)}, {counts}")
    return result


def run_benchmark(manifest_path: Path, prediction_dir: Path, output: Path, models: list[str], strict: bool) -> None:
    manifest_rows = read_records(manifest_path)
    manifest = validate_manifest(manifest_rows, strict)
    output.mkdir(parents=True, exist_ok=True)
    model_summaries, all_rows = [], []
    by_model: dict[str, list[dict[str, Any]]] = {}
    for model in models:
        path = prediction_dir / f"{model}.jsonl"
        raw = read_records(path) if path.exists() else []
        seen: set[str] = set()
        rows = []
        for item in raw:
            sid = str(item.get("sample_id", "")).strip()
            if sid not in manifest or sid in seen:
                continue
            seen.add(sid)
            rows.append(normalize_prediction(item, manifest, model))
        for sid in manifest:
            if sid not in seen:
                rows.append(normalize_prediction({"sample_id": sid, "status": "missing", "failure_reason": "no prediction record"}, manifest, model))
        rows.sort(key=lambda x: x["sample_id"])
        by_model[model] = rows
        all_rows.extend(rows)
        y_true, y_pred = [x["true_label"] for x in rows], [x["emotion"] for x in rows]
        # Invalid outputs stay in the confusion matrix as ``__invalid__`` and
        # count as wrong for accuracy, but task Macro-F1 is strictly the six
        # required emotion classes.
        metric = compute_metrics(y_true, y_pred, macro_labels=EMOTIONS)
        latencies = [x["latency_ms"] for x in rows if x["latency_ms"] is not None]
        costs = [x["cost_usd"] for x in rows if x["cost_usd"] is not None]
        summary = {"model": model, "metrics": metric, "json_valid_rate": sum(x["valid_json"] for x in rows) / len(rows),
                   "mean_latency_ms": mean(latencies) if latencies else None, "p95_latency_ms": percentile(latencies, .95),
                   "api_calls": len(raw), "total_cost_usd": sum(costs) if costs else None,
                   "failures": sum(not x["valid_json"] for x in rows)}
        model_summaries.append(summary)
        model_dir = output / model
        model_dir.mkdir(exist_ok=True)
        write_jsonl(model_dir / "per_item_predictions.jsonl", rows)
        write_json(model_dir / "metrics.json", summary)
        write_confusion_csv(model_dir / "confusion_matrix.csv", metric["labels"], metric["confusion_matrix"])
        write_confusion_svg(model_dir / "confusion_matrix.svg", metric["labels"], metric["confusion_matrix"])
    write_jsonl(output / "all_predictions.jsonl", all_rows)
    write_json(output / "benchmark_summary.json", {"models": model_summaries, "sample_count": len(manifest)})
    write_summary_csv(output / "model_comparison.csv", model_summaries)
    write_intensity_report(output, by_model)
    write_typical_confusions(output, by_model)
    write_case_sets(output, by_model, manifest_rows)
    write_evidence_template(output, by_model, manifest_rows)
    write_presentation_outline(output, model_summaries)


def write_summary_csv(path: Path, summaries: list[dict]) -> None:
    fields = ["model", "accuracy", "macro_f1", "json_valid_rate", "mean_latency_ms", "p95_latency_ms", "api_calls", "total_cost_usd", "failures"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for x in summaries:
            writer.writerow({"model": x["model"], "accuracy": x["metrics"]["accuracy"], "macro_f1": x["metrics"]["macro_avg"]["f1"],
                             **{key: x[key] for key in fields[3:]}})


def write_intensity_report(output: Path, by_model: dict[str, list[dict]]) -> None:
    report = []
    for model, rows in by_model.items():
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows: groups[row["intensity"]].append(row)
        for intensity, items in sorted(groups.items()):
            m = compute_metrics(
                [x["true_label"] for x in items], [x["emotion"] for x in items], macro_labels=EMOTIONS
            )
            report.append({"model": model, "intensity": intensity, "count": len(items), "accuracy": m["accuracy"], "macro_f1": m["macro_avg"]["f1"]})
    write_json(output / "intensity_metrics.json", report)


def write_typical_confusions(output: Path, by_model: dict[str, list[dict]]) -> None:
    """Select each model's two most frequent cross-emotion mistakes.

    Invalid responses remain errors in the main confusion matrix.  They are not
    named here because a typical emotion confusion must be between two of the
    six task emotions.
    """
    result = []
    for model, rows in by_model.items():
        pairs: dict[tuple[str, str], list[str]] = defaultdict(list)
        for row in rows:
            true_label, predicted = row["true_label"], row["emotion"]
            if true_label in EMOTIONS and predicted in EMOTIONS and true_label != predicted:
                pairs[(true_label, predicted)].append(row["sample_id"])
        top_two = sorted(pairs.items(), key=lambda item: (-len(item[1]), item[0]))[:2]
        result.append({
            "model": model,
            "top_confusions": [
                {
                    "true_label": true_label,
                    "predicted_label": predicted,
                    "count": len(sample_ids),
                    "sample_ids": sorted(sample_ids),
                }
                for (true_label, predicted), sample_ids in top_two
            ],
        })
    write_json(output / "typical_top2_confusions.json", result)


def write_case_sets(output: Path, by_model: dict[str, list[dict]], manifest: list[dict]) -> None:
    indexed = {model: {x["sample_id"]: x for x in rows} for model, rows in by_model.items()}
    text_groups: dict[str, list[dict]] = defaultdict(list)
    for row in manifest:
        key = str(row.get("text_id", row.get("sentence_id", ""))).strip()
        if key: text_groups[key].append(row)
    paired = []
    for key, rows in text_groups.items():
        labels = {x["true_label"] for x in rows}
        if len(rows) >= 2 and len(labels) >= 2:
            samples = [
                {
                    "sample_id": x["sample_id"], "audio_path": x.get("audio_path", ""),
                    "true_label": x["true_label"], "intensity": x.get("intensity", "Unspecified"),
                    "predictions": {model: indexed[model][x["sample_id"]]["emotion"] for model in by_model},
                }
                for x in rows
            ]
            mistakes = sum(
                prediction != sample["true_label"]
                for sample in samples for prediction in sample["predictions"].values()
            )
            disagreements_count = sum(len(set(sample["predictions"].values())) - 1 for sample in samples)
            paired.append({
                "text_id": key, "emotion_count": len(labels), "model_error_count": mistakes,
                "model_disagreement_count": disagreements_count, "samples": samples,
            })
    disagreements = []
    for row in manifest:
        predictions = {model: indexed[model][row["sample_id"]]["emotion"] for model in by_model}
        if len(set(predictions.values())) > 1 or any(value != row["true_label"] for value in predictions.values()):
            wrong_models = [model for model, value in predictions.items() if value != row["true_label"]]
            disagreements.append({
                "sample_id": row["sample_id"], "true_label": row["true_label"],
                "audio_path": row.get("audio_path", ""), "intensity": row.get("intensity", "Unspecified"),
                "predictions": predictions, "wrong_models": wrong_models,
                "wrong_model_count": len(wrong_models),
                "prediction_disagreement_count": len(set(predictions.values())) - 1,
            })
    selected_pairs = sorted(
        paired,
        key=lambda item: (-item["model_error_count"], -item["model_disagreement_count"], item["text_id"]),
    )[:3]
    selected_cases = sorted(
        disagreements,
        key=lambda item: (-item["wrong_model_count"], -item["prediction_disagreement_count"], item["sample_id"]),
    )[:3]
    write_json(output / "same_text_different_emotion_cases.json", paired)
    write_json(output / "error_or_disagreement_cases.json", disagreements)
    write_json(output / "selected_same_text_different_emotion_cases.json", selected_pairs)
    write_json(output / "selected_error_or_disagreement_cases.json", selected_cases)


def write_evidence_template(output: Path, by_model: dict[str, list[dict]], manifest: list[dict]) -> None:
    chosen = []
    for label in EMOTIONS:
        chosen.extend(sorted((x for x in manifest if x["true_label"] == label), key=lambda x: str(x["sample_id"]))[:4])
    index = {model: {x["sample_id"]: x for x in rows} for model, rows in by_model.items()}
    fields = ["sample_id", "true_label", "audio_path", "model", "prediction", "evidence", "confidence", "score_0_2", "reviewer", "review_notes"]
    with (output / "evidence_review_template.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for item in chosen:
            for model in by_model:
                pred = index[model][item["sample_id"]]
                writer.writerow({"sample_id": item["sample_id"], "true_label": item["true_label"], "audio_path": item.get("audio_path", ""),
                                 "model": model, "prediction": pred["emotion"], "evidence": pred["evidence"], "confidence": pred["confidence"],
                                 "score_0_2": "", "reviewer": "", "review_notes": ""})


def write_presentation_outline(output: Path, summaries: list[dict]) -> None:
    lines = ["# 细粒度语音理解展示 PPT", "", "建议 6 页。将下列占位内容替换为实际图表和案例，不要在无结果时补造数字。", "",
             "## 1 任务与实验设置", "- 120 条 CREMA-D 音频，六类情绪各 20 条。", "- 四模型统一零样本提示，每条音频一次调用，仅输入音频。", "- 输出情绪、可听见的声学证据与自评置信度。", "",
             "## 2 总体表现", "- 插入 `model_comparison.csv` 的 Accuracy、Macro-F1、JSON 有效率和延迟。", "- 主要综合指标使用 Macro-F1。", "",
             "## 3 类别混淆", "- 并列展示四个 `*/confusion_matrix.svg`。", "- 每个模型指出两类频繁混淆，不把无效输出删除。", "",
             "## 4 强度与同文本对照", "- 使用 `intensity_metrics.json`，将 Unspecified 单列。", "- 从 `same_text_different_emotion_cases.json` 选择至少 3 组相同文本、不同情绪样本。", "",
             "## 5 错误和模型分歧", "- 从 `error_or_disagreement_cases.json` 选择至少 3 条。", "- 展示音频编号、真值、四模型预测及其证据，并说明可听见的线索。", "",
             "## 6 声学证据核听", "- 使用 `evidence_review_template.csv` 的 0/1/2 人工评分汇总比较模型。", "- 0 不符，1 笼统，2 具体且吻合。报告不能把模型的文字解释当作核听结论。", "",
             "## 当前汇总"]
    for item in summaries:
        lines.append(f"- {item['model']}: Accuracy {item['metrics']['accuracy']:.4f}, Macro-F1 {item['metrics']['macro_avg']['f1']:.4f}, JSON 有效率 {item['json_valid_rate']:.2%}")
    (output / "presentation_outline.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-model CREMA-D emotion benchmark scorer")
    parser.add_argument("--manifest", required=True, type=Path, help="CSV/JSONL with sample_id,audio_path,true_label,intensity,text_id")
    parser.add_argument("--predictions-dir", required=True, type=Path, help="one <model>.jsonl file per model")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--strict-task", action="store_true", help="enforce 120 samples / 20 per six labels")
    args = parser.parse_args()
    run_benchmark(args.manifest, args.predictions_dir, args.output, args.models, args.strict_task)


if __name__ == "__main__":
    main()
