"""Export finished predictions, metrics, review sheets and comparison plots."""
import argparse
import csv
import json
import random
import sqlite3
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluate import INTENSITIES, LABELS, MODELS
from normalize_output import normalize

CLASSES = tuple(LABELS.values())


def table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return a / b if b else 0.0


def svg(path, title, rows, cols, values, normalize, decimals):
    width = 175 + len(cols) * 86
    height = 90 + len(rows) * 34
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="13">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="10" y="22">{title}</text>']
    for j, col in enumerate(cols):
        parts.append(f'<text x="{185+j*86}" y="56">{col}</text>')
    for i, name in enumerate(rows):
        y = 66 + i*34
        parts.append(f'<text x="10" y="{y+20}">{name}</text>')
        for j, n in enumerate(values[i]):
            x = 170 + j*86
            shade = round(255 - 125 * min(1, n/normalize))
            parts.append(f'<rect x="{x}" y="{y}" width="84" height="32" fill="rgb({shade},218,237)"/>')
            parts.append(f'<text x="{x+30}" y="{y+20}">{n:.{decimals}f}</text>')
    path.write_text("\n".join(parts + ["</svg>"]))


def report(folder):
    dbfile = folder / "run.sqlite"
    if not dbfile.is_file():
        raise ValueError("Missing run.sqlite")
    with sqlite3.connect(dbfile) as db:
        setup = json.loads(db.execute("SELECT data FROM setup WHERE id=1").fetchone()[0])
        models = [model for model in MODELS if model in setup["models"]]
        samples = {s["sample_id"]: s for s in setup["samples"]}
        data = []
        for sid, model, raw in db.execute("SELECT sample,model,data FROM predictions ORDER BY sample,model"):
            cfg = setup["models"][model]
            data.append(dict(samples[sid], model=model, requested_id=cfg["id"],
                             parameters=cfg.get("parameters", {}), **json.loads(raw)))
    if len(data) != len(samples)*len(models):
        raise ValueError("Incomplete run; resume evaluate.py before scoring")
    with (folder/"predictions.jsonl").open("w") as stream:
        for r in data:
            print(json.dumps(r, ensure_ascii=False), file=stream)
    with (folder / "normalized_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in data:
            status, output = normalize(row)
            entry = dict(sample_id=row["sample_id"], model=row["model"],
                         raw_status=row["status"], status=status, output=output)
            print(json.dumps(entry, ensure_ascii=False, allow_nan=False), file=stream)
    columns = ["sample_id","filename","sentence","speaker","intensity","truth","model","emotion",
               "evidence","confidence","status","error","latency_s"]
    table(folder/"predictions.csv", columns, data)
    means, per_class, strengths, confusions = [], [], [], []
    for model in models:
        rows = [r for r in data if r["model"] == model]
        counts = Counter((r["truth"], r.get("emotion","invalid")) for r in rows)
        scores = []
        for label in CLASSES:
            tp = counts[label,label]
            actual = sum(n for (a,b), n in counts.items() if a == label)
            predicted = sum(n for (a,b), n in counts.items() if b == label)
            f1 = ratio(2*tp, actual+predicted)
            scores.append(f1)
            per_class.append(dict(model=model,emotion=label,precision=ratio(tp,predicted),recall=ratio(tp,actual),f1=f1))
        for (a,b), n in sorted(counts.items(), key=lambda item: -item[1]):
            if a != b and b != "invalid":
                confusions.append(dict(model=model, truth=a, predicted=b, count=n))
                if sum(r["model"] == model for r in confusions) == 2:
                    break
        lat = [r["latency_s"] for r in rows if "latency_s" in r]
        costs = [r["cost"] for r in rows if isinstance(r.get("cost"), (int,float))]
        means.append(dict(model=model,accuracy=sum(counts[c,c] for c in CLASSES)/len(rows),
                          macro_f1=np.mean(scores),json_valid=sum(r["status"] in ("valid","invalid_fields") for r in rows)/len(rows),
                          fields_valid=sum(r["status"]=="valid" for r in rows)/len(rows),
                          calls_with_outcome=len(lat),unknown_outcome=len(rows)-len(lat),
                          mean_latency_s=np.mean(lat) if lat else None,p95_latency_s=np.percentile(lat,95) if lat else None,
                          cost_records=len(costs),reported_cost_sum=sum(costs) if costs else None))
        for intensity in INTENSITIES.values():
            subset = [r for r in rows if r["intensity"]==intensity]
            strengths.append(dict(model=model,intensity=intensity,n=len(subset),
                                  accuracy=sum(r.get("emotion")==r["truth"] for r in subset)/len(subset) if subset else None))
        cols = (*CLASSES, "invalid")
        svg(folder/f"confusion-{model}.svg", f"{model} | rows: reference, columns: prediction",
            CLASSES, cols, [[counts[a,b] for b in cols] for a in CLASSES], 20, 0)
    for name, rows in [("metrics",means),("per_class",per_class),("intensities",strengths)]:
        table(folder/f"{name}.csv", rows[0].keys(), rows)
    table(folder/"top_confusions.csv", ["model","truth","predicted","count"], confusions)
    svg(folder/"comparison.svg","Classification metrics",models,["Accuracy","Macro-F1"],
        [[r["accuracy"],r["macro_f1"]] for r in means],1,3)
    rng = random.Random(42)
    selected = set()
    for c in CLASSES:
        selected.update(rng.sample(sorted(s for s in samples if samples[s]["truth"]==c),4))
    review = folder/"listening.csv"
    if not review.exists():  # Preserve manual annotations when regenerating reports.
        table(review, ["sample_id","filename","model","truth","emotion","status","evidence","position","heard","score"],
              (r for r in data if r["sample_id"] in selected))
    table(folder/"error_cases.csv", columns, (r for r in data if r.get("emotion") != r["truth"]
          or any(other.get("emotion") != r.get("emotion") for other in data if other["sample_id"]==r["sample_id"])))
    pairs = [dict(sentence=a["sentence"],a=a["sample_id"],b=b["sample_id"],emotion_a=a["truth"],
                  emotion_b=b["truth"],same_speaker=a["speaker"]==b["speaker"])
             for a,b in combinations(samples.values(),2) if a["sentence"]==b["sentence"] and a["truth"]!=b["truth"]]
    table(folder/"same_text_pairs.csv",["sentence","a","b","emotion_a","emotion_b","same_speaker"],
          sorted(pairs,key=lambda p:not p["same_speaker"]))
    with review.open(encoding="utf-8-sig") as stream:
        annotated = list(csv.DictReader(stream))
    quality = []
    for model in models:
        scores = [int(r["score"]) for r in annotated if r["model"]==model and r["score"].strip()]
        if any(s not in (0,1,2) for s in scores):
            raise ValueError("Listening scores must be 0, 1 or 2")
        quality.append(dict(model=model, reviewed=len(scores),mean_score=np.mean(scores) if scores else None,
                            score_0=scores.count(0),score_1=scores.count(1),score_2=scores.count(2)))
    table(folder/"evidence_quality.csv",quality[0].keys(),quality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output)
