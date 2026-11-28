"""Run the four-model evaluation against organizer-provided HTTP endpoints."""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODELS = ("Qwen2.5-Omni-7B", "MiniCPM-o 2.6", "GPT-Audio-1.5", "Gemini 3.8 Flash")
LABELS = dict(ANG="anger", DIS="disgust", FEA="fear", HAP="happy", NEU="neutral", SAD="sad")
INTENSITIES = dict(LO="Low", MD="Medium", HI="High", XX="Unspecified")
PROMPT = Path(__file__).with_name("emotion_prompt.txt").read_text().strip()


def read_manifest(path, root):
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sid, name = row["sample_id"], row["filename"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
                raise ValueError(f"Invalid sample_id: {sid}")
            match = re.fullmatch(r"(\d{4})_([A-Z]{3})_(ANG|DIS|FEA|HAP|NEU|SAD)_(LO|MD|HI|XX)\.wav", name)
            if not match:
                raise ValueError(f"Invalid CREMA-D filename: {name}")
            speaker, sentence, label, intensity = match.groups()
            wav = root / name
            with wave.open(str(wav)) as audio:
                if audio.getnframes() == 0:
                    raise ValueError(f"Empty WAV: {name}")
            samples.append(dict(sample_id=sid, filename=name, speaker=speaker, sentence=sentence,
                                truth=LABELS[label], intensity=INTENSITIES[intensity],
                                sha256=hashlib.sha256(wav.read_bytes()).hexdigest()))
    for key in ("sample_id", "filename"):
        if len({s[key] for s in samples}) != len(samples):
            raise ValueError(f"Duplicate {key}")
    if Counter(s["truth"] for s in samples) != Counter({label: 20 for label in LABELS.values()}):
        raise ValueError("Expected 120 samples, 20 per emotion")
    return sorted(samples, key=lambda s: s["sample_id"])


def reject_constant(token):
    raise ValueError(token)


def parse(raw):
    if not raw.strip():
        return "empty", {}
    try:
        obj = json.loads(raw, parse_constant=reject_constant)
    except ValueError:
        return "invalid_json", {}
    if isinstance(obj, dict) and set(obj) == {"emotion", "evidence", "confidence"}:
        c = obj["confidence"]
        if (obj["emotion"] in LABELS.values() and isinstance(obj["evidence"], str)
                and obj["evidence"].strip() and type(c) in (float, int) and 0 <= c <= 1):
            return "valid", obj
    return "invalid_fields", {}


def request_for(cfg, audio, prompt=PROMPT):
    data = base64.b64encode(audio).decode("ascii")
    headers = {"Content-Type": "application/json"}
    key = os.environ[cfg["key_env"]] if cfg.get("key_env") else None
    params = cfg.get("parameters", {})
    if cfg["protocol"] == "gemini":
        if key:
            headers["x-goog-api-key"] = key
        body = dict(contents=[dict(parts=[{"inline_data": {"mime_type": "audio/wav", "data": data}},
                                          {"text": prompt}])], generationConfig=params)
    else:
        if key:
            headers["Authorization"] = "Bearer " + key
        content = [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
                   {"type": "text", "text": prompt}]
        body = dict(params, model=cfg["id"], messages=[dict(role="user", content=content)])
    return urllib.request.Request(cfg["url"], json.dumps(body).encode(), headers)


def invoke(req, cfg):
    start = time.perf_counter()
    record = dict(called_at=datetime.now(timezone.utc).isoformat(), raw="", status="call_failed",
                  actual_version=None, usage=None, cost=None, error=None)
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            record["response_body"] = response.read().decode("utf-8", errors="replace")
        obj = json.loads(record["response_body"])
        if cfg["protocol"] == "gemini":
            record.update(actual_version=obj.get("modelVersion"), usage=obj.get("usageMetadata"))
            parts = obj["candidates"][0].get("content", {}).get("parts", [])
            raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        else:
            record.update(actual_version=obj.get("model"), usage=obj.get("usage"))
            raw = obj["choices"][0]["message"].get("content") or ""
        if not isinstance(raw, str):
            raise ValueError("Expected text content")
        record["raw"] = raw
        record["status"], fields = parse(raw)
        record.update(fields)
        if record["status"] != "valid":
            record["error"] = record["status"]
        if isinstance(record["usage"], dict):
            record["cost"] = record["usage"].get("cost")
    except urllib.error.HTTPError as exc:
        record.update(error=str(exc), response_body=exc.read().decode(errors="replace"))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        record["error"] = str(exc)
    record["latency_s"] = time.perf_counter() - start
    return record


def run(args):
    samples = read_manifest(args.manifest, args.audio)
    configs = json.loads(args.config.read_text())
    model = getattr(args, "model", None)
    if model:
        if model not in configs:
            raise ValueError(f"Missing endpoint configuration for {model}")
        configs = {model: configs[model]}
    elif set(configs) != set(MODELS):
        raise ValueError("Configure exactly the four task models")
    for cfg in configs.values():
        if cfg["protocol"] not in ("chat", "gemini") or not cfg["id"] or not cfg["url"].startswith(("https://", "http://")):
            raise ValueError("Invalid protocol, id or endpoint URL")
        if cfg.get("key_env") and not os.environ.get(cfg["key_env"]):
            raise ValueError(f'Missing environment variable {cfg["key_env"]}')
        reserved = {"messages", "model", "tools", "n", "stream", "contents"}
        if reserved.intersection(cfg.get("parameters", {})):
            raise ValueError("Reserved request parameter")
    args.output.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.output / "run.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS setup (id INTEGER PRIMARY KEY, data TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS predictions (sample TEXT, model TEXT, data TEXT, PRIMARY KEY(sample,model))")
    setup = json.dumps(dict(samples=samples, models=configs, prompt=PROMPT), sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO setup VALUES (1,?)", (setup,))
        if db.execute("SELECT data FROM setup WHERE id=1").fetchone()[0] != setup:
            raise ValueError("Manifest, prompt or model configuration changed; use another output directory")
    for model, cfg in configs.items():
        for sample in samples:
            sid = sample["sample_id"]
            if db.execute("SELECT 1 FROM predictions WHERE sample=? AND model=?", (sid, model)).fetchone():
                continue
            audio = (args.audio / sample["filename"]).read_bytes()
            if hashlib.sha256(audio).hexdigest() != sample["sha256"]:
                raise ValueError(f"Audio changed: {sid}")
            req = request_for(cfg, audio)
            # Reserve before transmission. A crash leaves the outcome unknown and never resends it.
            pending = json.dumps(dict(status="interrupted", error="Call outcome unknown", raw=""))
            with db:
                claimed = db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?,?)", (sid, model, pending)).rowcount
            if claimed:
                result = invoke(req, cfg)
                with db:
                    db.execute("UPDATE predictions SET data=? WHERE sample=? AND model=?",
                               (json.dumps(result, ensure_ascii=False), sid, model))
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "audio", "config", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--model", choices=MODELS, help="Run one model in a separate output directory")
    run(parser.parse_args())
