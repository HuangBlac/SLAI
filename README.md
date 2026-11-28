# SLAI · 细粒度语音理解

深圳河套学院秋令营项目五研究两个问题：能否从录音判断情绪，给出的声学依据能否在原声中核实。截至 2026-11-27，已完成一条中文录音的特征提取试验，尚未训练分类器或进行整批评测。[考核说明](深圳河套学院秋令营实训-考核说明.pdf)

## 已验证的单条结果

样本为 SECap 的“人生就像剥洋葱，总有一片会让你流泪”，时长 4.41 秒。脚本在 Colab T4 上计算四个数值，再把同一音频交给 Qwen2.5-Omni-3B 的 Thinker，以 FP16 推理并输出文本。[原始录音](https://github.com/thuhcsi/SECap/blob/main/dataset/wav/tx_emotion_00201000107.wav) · [逐条特征 CSV](tx_emotion_00201000107_features.csv)

| 特征 | 这条录音的结果 |
|---|---|
| 有声帧基频中位数 | 234.14 Hz |
| 基频第 90 与第 10 百分位之比换算的音程 | 5.66 个半音 |
| 最长内部低能量区间 | 0.72 秒，约在 1.82–2.54 秒 |
| 末三分之一相对首三分之一的平均电平差 | −1.00 dB，含停顿 |
| 模型对局部发颤、拖长、重音的判断 | 三项均为 `absent`，未给出逐项依据 |

**CSV 复验。** 首次运行时，模型返回单引号字典，随后生成无关对话，旧解析器报错。脚本和笔记本现均接受标准 JSON 或这种单行字典，检查三项状态；判为 `present` 时还须提供具体依据。使用[该次 T4 原始回答](artifacts/tx_emotion_00201000107/model_output.txt)和原录音在本地回放，自动生成的 CSV 与仓库样本逐字节一致。

**核听断点。** 人工描述提到“声音颤抖”，未标位置。自动字位与两种基频估计提示先回听“你流泪”（约 3.54–3.90 秒）；起伏跨越字界，现有曲线不足以确认漏检。此项保留为待人工核听。 [句末原速片段](artifacts/tx_emotion_00201000107/ending.wav) · [基频图](artifacts/tx_emotion_00201000107/pitch.png) · [人工描述](https://github.com/thuhcsi/SECap/blob/main/dataset/fid2captions.json)

## 运行入口

本地使用 Python 3.10.22。在项目根目录运行 `source .venv/bin/activate`，VS Code 选择 `.venv/bin/python`。新检出时可用 `python3.10 -m venv .venv` 创建环境。

云端入口为 [Python 脚本](single_audio_colab.py)，也可将[笔记本](single_audio_colab.ipynb)上传到 Colab 后选择 GPU。两者均会安装实验依赖并下载同一条公开录音。已验证到模型输出的入口是官方 CLI：

```zsh
~/.local/bin/colab run --gpu T4 --timeout 600 single_audio_colab.py
```

CLI 出现重复授权提示时，先用 `~/.local/bin/colab sessions` 检查。此次已验证钥匙串授权有效；刷新令牌直连失败后，让 CLI 使用本机已配置的代理即可复用授权。

## 下一步与考核交付

1. 先回听候选片段，记录支持、矛盾或听不清及对应字词。扩展到多条录音时，单列格式错误和证据缺失的样本。
2. 确认正式数据、类别和划分。拟固定音频模型，分别用四项数值、三项模型特征及合并特征训练同一种轻量分类器，在同一测试集比较。
3. 按考核要求整理评测代码、逐条情绪预测、指标汇总、混淆矩阵、声学证据核听和展示 PPT。现有 CSV 是特征行；正式情绪预测、分类指标、混淆矩阵和 PPT 均待产出。
