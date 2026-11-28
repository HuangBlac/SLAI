"""Cache one audio-only Qwen description per selected CREMA-D clip."""
import argparse
from pathlib import Path

from crema_eval import select_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_wav", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-list", type=Path, help="Fixed 120 test IDs, one WAV stem per line")
    args = parser.parse_args()
    paths = sorted(args.audio_wav.glob("*.wav"))
    if len(paths) != 7442:
        parser.error("Expected the complete CREMA-D AudioWAV directory")
    train, test = select_split(paths, args.seed, args.test_list)
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    import librosa
    import torch
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    model_id = "Qwen/Qwen2.5-Omni-3B"
    processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="cuda:0").eval()
    prompt = ("Describe the audible pitch, loudness, timing and voice quality briefly in English. "
              "Identify where a change occurs. Avoid emotion labels and speculation.")
    messages = [dict(role="user", content=[dict(type="audio"), dict(type="text", text=prompt)])]
    template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    for path in train + test:
        target = args.evidence_dir / (path.stem + ".txt")
        if target.exists() and len(target.read_text().strip()) >= 2:
            continue
        audio, _ = librosa.load(path, sr=16000, mono=True)
        inputs = processor(text=template, audio=[audio], return_tensors="pt", padding=True).to(model.device, model.dtype)
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        description = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if len(description) < 2:
            raise ValueError(f"Empty description for {path}")
        temp = target.with_suffix(".tmp")
        temp.write_text(description)
        temp.replace(target)


if __name__ == "__main__":
    main()
