# GPT-Audio-1.5 单模型预评测

补跑后，120 条录音全部返回合规 JSON，判对 33 条，Accuracy 为 27.5%，Macro-F1 为 0.2217。保留首轮成功的 94 条，仅对 26 条连接失败的录音补跑，其中 2 条再次连接失败后重试成功，共追加 28 次请求。[更新指标](retry_26/metrics.csv) · [合并后逐条结果](retry_26/predictions.jsonl)

## 首轮结果

公开 CREMA-D 抽取 120 条，六类各 20 条。94 条返回合规 JSON，26 条调用失败，失败按错误计入。有效回答中判对 27/94（28.7%）。按完整清单计算，Accuracy 为 22.5%，Macro-F1 为 0.1860。正式成绩使用组织方清单另行评测。

## 抽样和开销

固定随机种子 42，选择 20 名不同演员。每位演员保留同一句子的六种情绪。IEO 有 9 组，其余 11 种句子各 1 组。所有录音均通过官方 Git LFS 对象的哈希校验。每个样本只登记一次请求，保留网络失败。数据按演员与句子配对，解释指标时须考虑样本之间的相关性。每类只有 20 条，一个样本会改变该类召回率 5 个百分点。[原始清单](manifest.csv) · [声学汇总与 SHA-256](acoustic_summary.csv)

120 次尝试的平均延迟 8.99 秒，P95 为 13.13 秒，含失败等待时间。94 次有用量回执，按公开牌价估算共 0.1528 美元。未返回用量的请求和独立的中文录音连通性测试未计入该估算。[用量与单价](usage_estimate.json) · [OpenAI 模型价格](https://developers.openai.com/api/docs/models/gpt-audio-1.5)

## 分类结果

94 次有效回答中有 78 次选择中性。典型错判为悲伤判成中性（14 条）和高兴判成中性（13 条）。逐类指标、混淆矩阵以及三组同文本样本见下列文件。[分情绪指标](per_class.csv) · [混淆矩阵](confusion-GPT-Audio-1.5.svg) · [5 页展示 PPT](GPT-Audio-1.5单模型预评测.pptx)

## 同一位演员说同一句话

从三个不同句子中各选一对模型均判为中性的样本，优先展示配对中基频中位数差异较大的例子。基频差反映表达方式的一个方面；独立样本的音高水平本身无法决定情绪。

**It's eleven o'clock**（演员 1072）

- sample_037 的表演标签为中性，F0 中位数 180 Hz，首末有效帧相距 2.60 秒。模型判为中性，理由为“整句话语气平稳，没有明显的起伏或情绪波动” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1072_IEO_NEU_XX.wav)
- sample_120 的表演标签为愤怒，F0 中位数 370 Hz，首末有效帧相距 1.20 秒。模型判为中性，理由为“整个语音过程中语调平稳，没有明显的高低起伏，声音表现平淡” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1072_IEO_ANG_MD.wav)

**The surface is slick**（演员 1032）

- sample_038 的表演标签为高兴，F0 中位数 243 Hz，首末有效帧相距 2.38 秒。模型判为中性，理由为“整段语音语调平稳，没有明显的音高波动或情绪起伏” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1032_TSI_HAP_XX.wav)
- sample_072 的表演标签为厌恶，F0 中位数 113 Hz，首末有效帧相距 2.66 秒。模型判为中性，理由为“从头到尾语调平稳，音量和语速都没有明显起伏” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1032_TSI_DIS_XX.wav)

**The airplane is almost full**（演员 1005）

- sample_026 的表演标签为愤怒，F0 中位数 211 Hz，首末有效帧相距 3.14 秒。模型判为中性，理由为“整段语音声调平稳、音量均匀，没有明显情绪起伏” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1005_TAI_ANG_XX.wav)
- sample_102 的表演标签为中性，F0 中位数 97 Hz，首末有效帧相距 3.30 秒。模型判为中性，理由为“整段语音语速平稳、语调均匀，没有明显的情绪波动或声调起伏” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1005_TAI_NEU_XX.wav)

## 三条错判的具体理由

以下案例按模型置信度降序，从不同真实类别中选取。自评置信度衡量模型对标签的把握。

- sample_052（演员 1082，Don't forget a jacket）表演为悲伤，判为中性，自评 0.89。原文为“整段语音语速平稳，音调没有明显波动，声音表现平淡。” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1082_DFA_SAD_XX.wav)
- sample_016（演员 1030，Maybe tomorrow it will be cold）表演为恐惧，判为中性，自评 0.86。原文为“整段语音语调平稳，没有明显的音高起伏或情绪波动。” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1030_MTI_FEA_XX.wav)
- sample_118（演员 1070，It's eleven o'clock）表演为高兴，判为中性，自评 0.85。原文为“整段语音语调平稳，没有明显的情绪起伏” [回听录音](https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/AudioWAV/1070_IEO_HAP_LO.wav)

## 声学证据核听

已生成 24 条核听记录，六类各 4 条。其中 21 条有证据可核听，3 条调用失败，缺失单列。逐帧 F0、RMS、MFCC 及内部低能量区间按 sample_id 存放在本地 .local/gpt-audio/acoustics/，录音在 .local/gpt-audio/AudioWAV/。本轮尚未取得逐条核对的音节数，语速分析保留有效跨度及扣除停顿后的时长。人工标注尚未开展，不能报告证据质量得分。[核听表](listening.csv) · [分类指标](metrics.csv) · [逐条原文](predictions.jsonl)
