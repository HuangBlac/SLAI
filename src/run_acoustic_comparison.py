"""Repeat a single-model pilot using frozen baseline settings and acoustic summaries."""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate import invoke, request_for


def feature_text(row, folder):
    fields = {k: round(float(row[k]), 3) for k in (
        "duration_s", "active_span_s", "span_without_internal_quiet_s",
        "f0_median_hz", "f0_p90_p10_semitones", "rms_dbfs")}
    fields["internal_quiet_intervals_s"] = json.loads(row["internal_quiet_intervals_s"])
    with (folder / "mfcc.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    fields["mfcc_mean_c0_to_c13"] = [
        round(statistics.mean(float(frame[f"c{i}"]) for frame in frames), 3)
        for i in range(14)]
    return "\n\n该录音的声学测量值：\n" + json.dumps(fields, allow_nan=False)


def run(args):
    with sqlite3.connect(args.baseline.resolve().as_uri() + "?mode=ro", uri=True) as db:
        setup = json.loads(db.execute("SELECT data FROM setup WHERE id=1").fetchone()[0])
    (model, cfg), = setup["models"].items()
    if cfg.get("key_env") and not os.environ.get(cfg["key_env"]):
        raise ValueError(f"Missing {cfg['key_env']}")
    with args.summary.open() as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    features = {}
    for sample in setup["samples"]:
        sid = sample["sample_id"]
        audio = (args.audio / sample["filename"]).read_bytes()
        if hashlib.sha256(audio).hexdigest() != sample["sha256"] or rows[sid]["sha256"] != sample["sha256"]:
            raise ValueError(f"Audio/summary mismatch for {sid}")
        features[sid] = feature_text(rows[sid], args.features / sid)
    setup["feature_suffixes"] = features
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / "run.sqlite"
    settings = json.dumps(setup, sort_keys=True)
    with sqlite3.connect(dest) as db:
        db.execute("CREATE TABLE IF NOT EXISTS setup (id INTEGER PRIMARY KEY, data TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS predictions (sample TEXT, model TEXT, data TEXT, PRIMARY KEY(sample,model))")
        db.execute("CREATE TABLE IF NOT EXISTS attempts (sample TEXT, data TEXT)")
        db.execute("INSERT OR IGNORE INTO setup VALUES (1,?)", (settings,))
        if db.execute("SELECT data FROM setup WHERE id=1").fetchone()[0] != settings:
            raise ValueError("Settings changed; select another output directory")

    def evaluate(sample):
        sid = sample["sample_id"]
        audio = (args.audio / sample["filename"]).read_bytes()
        req = request_for(cfg, audio, setup["prompt"] + features[sid])
        with sqlite3.connect(dest) as db:
            with db:
                pending = json.dumps(dict(status="interrupted", raw=""))
                claimed = db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?)",
                                     (sid, model, pending)).rowcount
                if not claimed and args.resume_connections:
                    claimed = db.execute("""UPDATE predictions SET data=? WHERE sample=? AND model=?
                        AND json_extract(data,'$.status')='call_failed'
                        AND json_extract(data,'$.response_body') IS NULL
                        AND json_extract(data,'$.error') LIKE '<urlopen error %'""",
                        (pending, sid, model)).rowcount
            if not claimed:
                return
            for delay in (0, 3, 10):
                time.sleep(delay)
                result = invoke(req, cfg)
                encoded = json.dumps(result, ensure_ascii=False)
                with db:
                    db.execute("INSERT INTO attempts VALUES (?,?)", (sid, encoded))
                if result["status"] != "call_failed" or "response_body" in result:
                    break
            with db:
                db.execute("UPDATE predictions SET data=? WHERE sample=? AND model=?", (encoded, sid, model))
            print(sid, result["status"], flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate, setup["samples"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "audio", "summary", "features", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--resume-connections", action="store_true", help="Retry previously finalized URL connection errors")
    run(parser.parse_args())
