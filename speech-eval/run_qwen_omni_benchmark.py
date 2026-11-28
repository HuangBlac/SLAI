"""Run Qwen2.5-Omni on a manifest without exposing labels or filenames to it.

The manifest is used locally only to locate audio and to associate the returned
result with a sample ID.  The model receives precisely one raw waveform and the
shared prompt for each record.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from finegrained_speech_eval.io import read_records, write_jsonl


EMOTIONS = {"anger", "disgust", "fear", "happy", "neutral", "sad"}
QWEN_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def parse_response(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Accept exactly one JSON object matching the task output contract."""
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
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return None, "confidence must be a number from 0 to 1"
    return {"emotion": emotion, "evidence": evidence.strip(), "confidence": float(confidence)}, None


def model_input(audio_path: Path, prompt: str) -> list[dict[str, Any]]:
    # The path is consumed by the local processor to load waveform samples.  It
    # is encoded as an audio placeholder, never injected into the chat text.
    # Do not add sample_id, filename, transcript, label, or manifest metadata.
    return [
        {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "audio", "path": str(audio_path)}, {"type": "text", "text": prompt}]},
    ]


def chat_end_token_ids(processor: Qwen2_5OmniProcessor) -> list[int]:
    """Use Qwen's ChatML end marker as generation EOS.

    Some local Qwen2.5-Omni checkpoints do not expose this in their generation
    config, which otherwise lets decoding continue into a synthetic next turn.
    """
    tokenizer = processor.tokenizer
    unknown = tokenizer.unk_token_id
    ids = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != unknown and token_id not in ids:
            ids.append(token_id)
    if not ids:
        raise RuntimeError("Could not determine Qwen ChatML end-token IDs")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Audio-only Qwen2.5-Omni CREMA-D inference")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("predictions/Qwen2.5-Omni-7B.jsonl"))
    parser.add_argument("--model", type=str, default="/data/jiayi/models/Qwen2.5-Omni-7B")
    parser.add_argument("--prompt", type=Path, default=Path("PROMPT_zh.txt"))
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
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
        raise SystemExit("Qwen2.5-Omni-7B inference requires a CUDA GPU")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto"
    ).eval()
    device = model.device
    eos_token_ids = chat_end_token_ids(processor)
    pad_token_id = processor.tokenizer.pad_token_id or eos_token_ids[0]
    parameters = {"max_new_tokens": args.max_new_tokens, "do_sample": False, "audio_preprocessor": "Qwen2_5OmniProcessor", "dtype": args.dtype}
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
            messages = model_input(audio_path, prompt)
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                padding=True,
            ).to(device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_token_ids,
                    pad_token_id=pad_token_id,
                )
            generated = generated[:, inputs.input_ids.shape[1]:]
            raw = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            result["raw_output"] = raw
            parsed, error = parse_response(raw)
            if error:
                result.update({"status": "invalid_json", "failure_reason": error})
            else:
                result.update({"status": "ok", **parsed})
        except Exception as exc:  # Keep one output row for every input sample.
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
