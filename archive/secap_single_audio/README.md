# SECap 单条音频预实验

现有 SECap 录音时长 4.41 秒，基频中位数为 234.14 Hz，句中 1.82–2.54 秒出现低能量区间。该区间可定位停顿；人工描述与 Qwen2.5-Omni-3B 对“声音颤抖”的分歧仍待核听。[样本原声](tx_emotion_00201000107/source.wav) · [测量汇总](tx_emotion_00201000107/acoustics/summary.json) · [模型原文](tx_emotion_00201000107/model_output.txt)

在项目根目录使用 Python 3.10。首次检出时运行第一行创建环境，随后复算：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install numpy==2.2.6 praat-parselmouth==0.4.7
.venv/bin/python src/extract_acoustics.py archive/secap_single_audio/tx_emotion_00201000107/source.wav .local/secap-replay --syllables 16
```

输出含 pitch.csv、rms.csv、mfcc.csv 和 summary.json。

单条推理入口为 [Colab 脚本](single_audio_colab.py)和 [Notebook](single_audio_colab.ipynb)。
