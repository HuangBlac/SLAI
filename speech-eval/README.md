# 细粒度语音理解评测管线

面向“情绪识别 + 声学证据描述”的离线评测。依赖仅为 Python 标准库；不需要 GPU，也不绑定某个模型。

## 任务书四模型评测

任务书规定的统一零样本评测可使用专用汇总器。推理程序应只传入音频和统一提示词，每个模型、每条样本仅调用一次；推理完成后把原始响应写为 `predictions/<模型标识>.jsonl`。模型标识严格为 `Qwen2.5-Omni-7B`、`MiniCPM-o 2.6`、`GPT-Audio-1.5`、`Gemini 3.8 Flash`。

清单（CSV/JSONL）必含 `sample_id,audio_path,true_label,intensity,text_id`；其中 `true_label` 取六类之一，`intensity` 取 Low/Medium/High 或 Unspecified。每条预测至少包含 `sample_id,emotion,evidence,confidence`，完整字段定义见 [prediction_schema.json](src/finegrained_speech_eval/prediction_schema.json)。失败、超时、空响应或不在六类的 `emotion` 会自动保留并按错误计。

```powershell
$env:PYTHONPATH = "src"
python -m finegrained_speech_eval.benchmark --manifest manifest.csv --predictions-dir predictions --output benchmark_results --strict-task
```

这会为每个模型生成逐条预测、指标及混淆矩阵，另输出：四模型对比表、Low/Medium/High/Unspecified 强度分组指标、同文本不同情绪案例、错误/分歧案例、以及六类各 4 条、共 96 行的声学证据人工核听表。核听表的 `score_0_2` 按任务书填写：0 不符、1 笼统、2 具体且吻合。

统一提示词在 [PROMPT_zh.txt](PROMPT_zh.txt)，示例样本清单在 [manifest.example.csv](manifest.example.csv)。评测结束后生成的 `presentation_outline.md` 给出六页展示 PPT 的图表与案例选择顺序，避免在无真实结果时编造结论。

## 输入格式

输入支持 CSV 或 JSONL，每条至少应含：

```json
{"id":"utt-001","audio_path":"audio/utt-001.wav","true_label":"anger","predicted_label":"sadness","prediction_score":0.41,"evidence_text":"语速偏快，能量较高"}
```

`audio_path` 可选；仅在启用 `--evidence-from-audio` 时使用。目前声学核听特征支持未压缩 PCM WAV。CSV 的列名与以上字段相同，且可用命令参数改名。

## 运行

```powershell
$env:PYTHONPATH = "src"
python -m finegrained_speech_eval --input predictions.jsonl --output results --evidence-from-audio
```

或安装后使用 `speech-eval`。自定义列名示例：

```powershell
python -m finegrained_speech_eval --input pred.csv --output results --id-column utterance_id --truth-column emotion --prediction-column pred_emotion
```

## 输出

- `per_item_predictions.jsonl`：规范化的逐条预测、对错、置信度与声学证据。
- `metrics.json`：accuracy、macro/weighted P/R/F1、每类指标和标签顺序。
- `confusion_matrix.csv` / `confusion_matrix.svg`：行是真实标签，列是预测标签。
- `acoustic_evidence_audit.jsonl`：优先列出误判、低置信度、音频读取失败的人工核听条目。
- `report.md`：指标摘要与产物索引。

声学证据是客观的波形测量（时长、RMS、峰值、零交叉率、能量动态范围、活跃帧比例），不能单独证明情绪；人工核听时应结合音频与原始标注确认。

## 测试

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```
