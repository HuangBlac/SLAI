"""Run MiniCPM-o 2.6 on a benchmark manifest using audio-only model input.

The model receives one 16 kHz mono waveform and the shared task prompt for
each manifest record.  Labels, sample IDs, filenames, text IDs, and intensity
metadata are never included in the model message.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import librosa
import torch
from transformers import AutoModel, AutoTokenizer

from finegrained_speech_eval.io import read_records, write_jsonl


EMOTIONS = {"anger", "disgust", "fear", "happy", "neutral", "sad"}


def parse_response(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Accept exactly one JSON object matching the common prediction schema."""
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, "JSON response is not an object"
    emotion = parsed.get("emotion")
    evidence = parsed.get("evidence")
    confidence = parsed.get("confidence")
    if emotion not in EMOTIONS:
        return None, "emotion must be one of the six required labels"
    if not isinstance(evidence, str) or not evidence.strip():
        return None, "evidence must be a non-empty string"
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        return None, "confidence must be a number from 0 to 1"
    return {
        "emotion": emotion,
        "evidence": evidence.strip(),
        "confidence": float(confidence),
    }, None


def response_text(response: Any) -> str:
    """Normalize MiniCPM remote-code return values without discarding output."""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        for key in ("text", "response", "content"):
            value = response.get(key)
            if isinstance(value, str):
                return value
    return str(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio-only MiniCPM-o 2.6 CREMA-D inference")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions/MiniCPM-o 2.6.jsonl"))
    parser.add_argument("--model", type=str, default="/data/jiayi/models/MiniCPM-o-2_6")
    parser.add_argument("--prompt", type=Path, default=Path("PROMPT_zh.txt"))
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--attn-implementation", default="sdpa", choices=("sdpa", "flash_attention_2"))
    parser.add_argument("--limit", type=int, help="Development-only limit; omit for the formal 120-item run")
    args = parser.parse_args()

    prompt = args.prompt.read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit("Prompt file is empty")
    manifest = read_records(args.manifest)
    if args.limit is not None:
        manifest = manifest[:args.limit]
    if not manifest:
        raise SystemExit("Manifest contains no samples")
    if not torch.cuda.is_available():
        raise SystemExit("MiniCPM-o 2.6 inference requires a CUDA GPU")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model,
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
        torch_dtype=dtype,
    ).eval().cuda()
    parameters = {
        "max_new_tokens": args.max_new_tokens,
        "sampling": False,
        "audio_sample_rate_hz": 16000,
        "audio_preprocessor": "librosa.load(mono=True)",
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
    }
    outputs: list[dict[str, Any]] = []

    for index, item in enumerate(manifest, 1):
        sample_id = str(item.get("sample_id", "")).strip()
        audio_path = Path(str(item.get("audio_path", "")))
        result: dict[str, Any] = {
            "sample_id": sample_id,
            "model_version": args.model,
            "parameters": parameters,
        }
        started = time.perf_counter()
        try:
            if not sample_id:
                raise ValueError("manifest row has no sample_id")
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            # This is raw waveform input; neither the path nor manifest metadata
            # is inserted into the text prompt sent to the model.
            audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)
            messages = [{"role": "user", "content": [prompt, audio]}]
            with torch.inference_mode():
                response = model.chat(
                    msgs=messages,
                    tokenizer=tokenizer,
                    sampling=False,
                    max_new_tokens=args.max_new_tokens,
                    generate_audio=False,
                )
            raw = response_text(response)
            result["raw_output"] = raw
            parsed, error = parse_response(raw)
            if error:
                result.update({"status": "invalid_json", "failure_reason": error})
            else:
                result.update({"status": "ok", **parsed})
        except Exception as exc:  # Keep one output record for every manifest row.
            result.update({"status": "failed", "failure_reason": f"{type(exc).__name__}: {exc}"})
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        outputs.append(result)
        print(f"[{index}/{len(manifest)}] {sample_id}: {result['status']} ({result['latency_ms']:.0f} ms)", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, outputs)
    successful = sum(row.get("status") == "ok" for row in outputs)
    print(f"Wrote {len(outputs)} rows to {args.output}; valid JSON: {successful}/{len(outputs)}")


if __name__ == "__main__":
    main()
