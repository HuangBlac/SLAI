# SLAI · 音频大模型的情绪判断与声学证据评测

同一句话换一种情绪说出来，模型能否听出差别？即使情绪判对了，它提到的停顿、升调或音量变化能否在原声里找到？本项目在同一批 CREMA-D 录音上比较四款模型，分别评价六类情绪判断和声学证据质量。

**当前进度（2026-11-28）**：已用 GPT-Audio-1.5 在公开 CREMA-D 抽取的 120 条录音上完成单模型预评测，对首轮连接失败的 26 条补跑后，120 条均返回合规 JSON，判对 33 条，Accuracy 为 27.5%，Macro-F1 为 0.2217。[补跑后指标](artifacts/gpt_audio_cremad_pilot/retry_26/metrics.csv)。正式四模型评测待组织方清单与其余模型就绪。[本次结果与案例](artifacts/gpt_audio_cremad_pilot/README.md) · [评测建模说明](docs/评测脚本建模说明.md)

## 仓库目录

- [src/](src/) 存放正式评测入口、声学特征提取脚本及预实验 Notebook。
- [docs/](docs/) 存放评测方案和[考核说明](docs/深圳河套学院秋令营实训-考核说明.pdf)。
- [artifacts/](artifacts/) 存放样本录音、测量结果和模型原始回答。

## 正式评测怎么做

| 项目 | 约定 |
|---|---|
| 数据 | 组织方从 CREMA-D 指定 120 条录音，六类各 20 条。评测端保存匿名 sample_id 与原始文件名的对应关系。 |
| 模型 | Qwen2.5-Omni-7B、MiniCPM-o 2.6、GPT-Audio-1.5、Gemini 3.8 Flash。后两项沿用任务书标识，运行时记录实际 API ID。 |
| 输入 | 每次提供一条匿名音频和统一提示词。转写、参考标签、带情绪编码的文件名和外部提取的特征均留在评测端。 |
| 调用 | 统一零样本设置，每模型每条录音调用一次，共 480 次；提示词在正式运行前固定。使用组织方提供的环境、接口与额度。 |
| 输出 | 一个标准 JSON 对象。emotion 从 anger、disgust、fear、happy、neutral、sad 中选一项；evidence 用一句话描述可听线索；confidence 为模型对所选标签的自评，约定为 0 到 1 的数值。 |
| 留存 | 保存原始回答、解析状态、失败原因、版本、参数、调用日期和延迟，闭源接口另记调用量与费用。无效或失败预测保留在分母内，按错误计。 |

## 声学证据怎么核查

每条录音独立提取一次带时间位置的基频（F0）、短时均方根振幅（RMS）、内部停顿和梅尔频率倒谱系数（MFCC）。有可靠音节数时，分别计算含停顿与扣除内部停顿的语速。四个模型共用这些测量结果。例如，模型若称“末词升调”，核听者可以查看末词的 F0 走势并回听原声；判断“后半句加快”则需要局部音节数和时间边界。

从六类情绪各抽 4 条，共用 24 条音频，最多核查 96 条回答。按 0 分（不符）、1 分（笼统）、2 分（具体且吻合）评价证据，缺失回答单列。将核听分数与标签正误关联，即可定位“情绪判对、理由不符”的具体样本。

## 本地复算已验证样本

现有 SECap 录音时长 4.41 秒，基频中位数为 234.14 Hz，句中 1.82–2.54 秒出现低能量区间。该区间可定位停顿；人工描述与 Qwen2.5-Omni-3B 对“声音颤抖”的分歧仍待核听。[样本原声](artifacts/tx_emotion_00201000107/source.wav) · [测量汇总](artifacts/tx_emotion_00201000107/acoustics/summary.json) · [模型原文](artifacts/tx_emotion_00201000107/model_output.txt)

在项目根目录使用 Python 3.10。首次检出时运行第一行创建环境，随后复算：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install numpy==2.2.6 praat-parselmouth==0.4.7
.venv/bin/python src/extract_acoustics.py artifacts/tx_emotion_00201000107/source.wav artifacts/tx_emotion_00201000107/acoustics --syllables 16
```

输出含 pitch.csv、rms.csv、mfcc.csv 和 summary.json。

## 运行正式评测

环境沿用上文的 Python 3.10 和声学依赖。将组织方清单整理为 UTF-8 CSV，必填列为 `sample_id,filename`，文件名保留 CREMA-D 原名，音频放在同一个目录。可选列 `syllables` 填写按实际发音核对的音节数。脚本检查样本与文件名唯一、六类各 20 条，并记录音频哈希。

复制 [模型接口配置示例](docs/endpoints.example.json)，将 url 换成组织方提供的完整 POST 地址，id 换成实际部署或 API 标识。chat 模式需要兼容 Chat Completions 的 input_audio 输入和文本回答；gemini 模式需要包含模型 ID 和 generateContent 操作的完整 URL。开源模型使用组织方部署的兼容接口；若只提供本地权重，须另接原生推理适配器。key_env 是密钥环境变量名，无鉴权的本地服务可删除该字段。URL 中不要写密钥。parameters 用于记录并传送该接口支持的推理参数。统一提示词见[实际调用文本](src/emotion_prompt.txt)。

```bash
.venv/bin/python src/evaluate.py manifest.csv AudioWAV endpoints.json evaluation
.venv/bin/python src/batch_acoustics.py manifest.csv AudioWAV evaluation/acoustics
.venv/bin/python src/score_evaluation.py evaluation
```

只运行一个已就绪的模型时，配置文件可以只写该模型。请为单模型结果指定独立目录；评分与核听表会根据实际运行模型生成。

```bash
.venv/bin/python src/evaluate.py manifest.csv AudioWAV endpoints.json evaluation-gpt --model GPT-Audio-1.5
.venv/bin/python src/score_evaluation.py evaluation-gpt
```

evaluate.py 在发请求前向 run.sqlite 登记样本与模型组合。重复执行相同命令会跳过已登记组合；进程中断时正在调用的一条记为结果未知，计错且不重发。评分应在推理进程退出后运行。predictions.jsonl 保留原始返回、版本、参数及用量。费用字段只汇总接口明确返回的 usage.cost，未返回费用时留空，闭源接口需结合账单补录并核对币种。Gemini 的实际版本取 modelVersion。

评分命令同时生成 `normalized_predictions.jsonl`。每行按 `sample_id` 和 `model` 对应一次调用，保留原始解析状态 `raw_status`。处理脚本接受原生 JSON、单个 Markdown 代码围栏包裹的 JSON，以及用英文键名和中英文冒号逐行标注的三个字段。校验通过后，`output` 保存 emotion、evidence、confidence，`status` 标明原本合规（`valid`）或经整理合规（`normalized`）。缺字段、标签越界或调用失败时，`output` 为 `null`。正式指标继续按原始回答计算。

评分输出逐条 CSV/JSONL、分类与强度指标、四张混淆矩阵及模型对比 SVG。同文本配对与错判分歧清单供选取展示案例。listening.csv 按每类 4 条固定抽样，四模型共用同一批音频。人工填写 position、heard 和 score 后再次运行评分命令即可更新 evidence_quality.csv；已填写的核听表会保留。未知结果单列，延迟采用有返回或失败记录的请求耗时。

## 交付与验收

- **分类效果**：报告 Accuracy、Macro-F1（主要综合指标）及六类 Precision、Recall、F1，绘制四张混淆矩阵。
- **差异与错误**：每个模型分析两类典型混淆，按 Low、Medium、High 和 Unspecified 分组；至少分析 3 组同文本不同情绪录音和 3 条错判或模型分歧案例。
- **输出与开销**：报告 JSON 有效率、平均及 P95 延迟、闭源接口调用量和费用。
- **交付文件**：评测代码或 Notebook、逐条预测 CSV/JSONL、指标汇总表、四模型对比图、混淆矩阵，以及汇报声学证据质量的 5–6 页 PPT。

## GPT-Audio-1.5 声学特征对照实验

沿用单模型预评测的 120 条录音，并从基线数据库读取原提示词、模型 ID 和请求参数。实验组在原提示词后追加每条录音的时长、有效跨度、扣除内部低能量段的跨度、内部低能量区间、F0 中位数和分位差、整体 RMS 电平，以及逐帧 MFCC 的 14 维均值（c0 至 c13）。文件名、样本编号和表演标签只用于本地匹配。用于比较的音频基线是补跑后的完整结果。

在项目根目录配置原接口的 GPT_AUDIO_KEY，准备同一批 WAV 和先前导出的逐帧声学特征后执行：

```bash
.venv/bin/python src/run_acoustic_comparison.py artifacts/gpt_audio_cremad_pilot/retry_26/run.sqlite .local/gpt-audio/AudioWAV artifacts/gpt_audio_cremad_pilot/acoustic_summary.csv .local/gpt-audio/acoustics artifacts/gpt_audio_cremad_features
.venv/bin/python src/score_evaluation.py artifacts/gpt_audio_cremad_features
```

实验数据库的 setup 表保存每条录音实际追加的文本，attempts 表保留每次请求结果。

120 条均返回合规回答。加入声学摘要后，准确率由 27.5% 升至 30.0%，Macro-F1 由 0.2217 升至 0.2683，中性预测由 97 条降至 76 条。逐条配对有 9 条由错转对、6 条由对转错。[两组指标](artifacts/gpt_audio_cremad_features/condition_comparison.csv) · [实验组逐条结果](artifacts/gpt_audio_cremad_features/predictions.csv)
