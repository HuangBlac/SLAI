import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.1", "accelerate", "praat-parselmouth", "librosa", "soundfile"])


from pathlib import Path
from urllib.request import urlretrieve
import hashlib, json
import numpy as np
import parselmouth
import torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor
import librosa
audio_id = 'tx_emotion_00201000107'
wav = Path(audio_id + '.wav')
urlretrieve('https://raw.githubusercontent.com/thuhcsi/SECap/main/dataset/wav/' + wav.name, wav)
assert hashlib.sha256(wav.read_bytes()).hexdigest() == '58bf6854028bd346c9a0c1cd4e3e2353f043dec4cc8e71d8e8b50d02eb42a349'
sound = parselmouth.Sound(str(wav))
x = sound.values[0]
f0 = sound.to_pitch(time_step=.01, pitch_floor=65, pitch_ceiling=600).selected_array['frequency']
p10, median, p90 = np.percentile(f0[f0 > 0], [10, 50, 90])
frame = round(.02 * sound.sampling_frequency)
frames = x[:len(x)//frame*frame].reshape(-1, frame)
rms = np.sqrt((frames**2).mean(axis=1))
quiet = rms < rms.max() * 10**(-30/20)
edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(int))).reshape(-1, 2)
internal = [(b-a)*.02 for a,b in edges if a>0 and b<len(quiet) and b-a>=8]
first, _, last = np.split(x,[len(x)//3,2*len(x)//3])
row = dict(audio_id=audio_id, f0_median_hz=round(median,2), f0_range_semitones=round(12*np.log2(p90/p10),2), longest_internal_quiet_s=round(max(internal,default=0),2), end_minus_start_db=round(10*np.log10(np.mean(last**2)/np.mean(first**2)),2))
print(row)

assert torch.cuda.is_available(), '请选择 GPU 运行时'
model_id = 'Qwen/Qwen2.5-Omni-3B'
processor = Qwen2_5OmniProcessor.from_pretrained(model_id)
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map='cuda:0').eval()
keys = ['voice_tremor','syllable_lengthening','word_emphasis']
prompt = '''Listen to this Mandarin recording. Judge audible local voice tremor, syllable lengthening relative to adjacent syllables, and word emphasis. Return only JSON with keys voice_tremor, syllable_lengthening, word_emphasis. For each return an object with status (present, absent, or uncertain) and evidence (a brief description; for present identify the word or approximate position). Judge delivery only.'''
messages = [{'role':'user','content':[{'type':'audio','audio':str(wav)}, {'type':'text','text':prompt}]}]
audio, _ = librosa.load(wav, sr=16000, mono=True)
inputs = processor(text=processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), audio=[audio], return_tensors='pt', padding=True).to(model.device,model.dtype)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=320, do_sample=False)
raw = processor.batch_decode(output[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
print(raw)
Path('model_output.txt').write_text(raw)

import ast
import csv

def parse_feature_states(raw):
    start = raw.find('{')
    if start < 0:
        raise ValueError('Model response contains no feature object')
    candidate = raw[start:]
    try:
        answer, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError:
        # The T4 run emitted one Python dictionary followed by unrelated dialogue.
        answer = ast.literal_eval(candidate.splitlines()[0])

    if not isinstance(answer, dict) or set(answer) != set(keys):
        raise ValueError('Expected exactly these model features: ' + ', '.join(keys))
    states = {}
    for key in keys:
        claim = answer[key]
        status = claim.get('status') if isinstance(claim, dict) else claim
        if status not in ('present', 'absent', 'uncertain'):
            raise ValueError(f'Invalid status for {key}: {status!r}')
        if status == 'present':
            evidence = claim.get('evidence') if isinstance(claim, dict) else None
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f'Missing evidence for {key}')
        states[key] = status
    return states

result = {**row, **parse_feature_states(raw)}
with Path('features.csv').open('w', encoding='utf-8', newline='') as output_file:
    writer = csv.DictWriter(output_file, fieldnames=result)
    writer.writeheader()
    writer.writerow(result)
print(Path('features.csv').read_text())
