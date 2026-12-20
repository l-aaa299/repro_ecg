# 心肌梗死心电检测 CNN 论文复现（PTBDB）

> 复现对象：Acharya U.R., Fujita H., Oh S.L., Hagiwara Y., Tan J.H., Adam M.
> *Application of deep convolutional neural network for automated detection of myocardial infarction using ECG signals.*
> **Information Sciences** 415–416 (2017) 190–198.
>
> 完整分析与结论见 **[REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md)**。

## 结果速览

| 实验 / 条件 | 划分方式 | 准确率 | 抓出心梗 SEN | 放行健康 SPEC |
|---|---|---:|---:|---:|
| 基线：全猜「心梗」 | — | 83.32% | 100% | 0% |
| 本复现 B | **按病人划分**（同一病人不同时出现在训练和测试） | **86.08%** | 93.77% | 47.65% |
| 论文 Table 3（带噪） | 按心搏随机（未按病人隔离） | 93.53% | — | — |
| 本复现 A | 按心搏随机（论文口径） | **99.75%** | 99.92% | 98.91% |

一句话结论：论文的方法（11 层 1D CNN）可复现，但按心搏随机划分会让同一病人的心跳在训练/测试间泄漏，成绩虚高；按病人划分后准确率降到 86.08%，只比「全猜心梗」高 2.8 个百分点。

![结果对照图](results/summary_comparison.png)

## 目录结构

```
E:\repro_ecg\
├─ code\
│  ├─ step0_view_record.py        # 读一条 .hea/.dat 并画 lead II 波形（预览用）
│  ├─ step1_build_beats.py        # 筛 200 人 → 切 651 点心搏 → data\processed\beats_noisy.npz
│  ├─ step2_train_cnn.py          # 实验 A：按心搏随机 10 折 × 60 轮（论文口径）
│  ├─ step2b_subject_split.py     # 实验 B：按病人划分 10 折 × 60 轮（严格对照）
│  └─ step3_make_summary_plot.py  # 画对照图 results\summary_comparison.png
├─ data\
│  ├─ ptbdb-1.0.0\ptb-diagnostic-ecg-database-1.0.0\   # 原始 PTBDB（约 1.7 GB）
│  └─ processed\beats_noisy.npz   # X(61936,651), y, groups, recs
├─ results\
│  ├─ step2_noisy_full.json            # 实验 A 结果
│  ├─ step2b_subject_split_full.json   # 实验 B 结果
│  ├─ summary_comparison.png
│  └─ step2_full.log / step2b_full.log # 训练日志
├─ requirements.txt
├─ README.md
└─ REPRODUCTION_REPORT.md
```

## 环境

- Windows 11 + Python 3.10.11（`E:\repro_ecg\.venv` 虚拟环境）
- GPU：NVIDIA GeForce RTX 5060 Laptop（CUDA 12.8），`torch 2.11.0+cu128`
- 主要包：`wfdb 4.3.1`、`numpy 2.2.6`、`scipy 1.15.3`、`PyWavelets 1.8.0`、`scikit-learn 1.7.2`、`pandas 2.3.3`、`matplotlib 3.10.9`

安装（需要联网 / 代理）：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# CPU 版即可跑通；GPU 版（RTX 50 系需要 cu128）：
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install wfdb numpy scipy PyWavelets scikit-learn matplotlib pandas
```

## 数据

PhysioNet **PTB Diagnostic ECG Database** v1.0.0（开放数据，ODC-By 1.0，无需申请）：

- 下载：<https://physionet.org/content/ptbdb/get-zip/1.0.0/>
- 解压到 `data\`，使数据文件位于 `data\ptbdb-1.0.0\ptb-diagnostic-ecg-database-1.0.0\`（内有 `patient001 … patient294`、`CONTROLS`、`RECORDS`、`README`）。
- `.dat` 是二进制信号文件，不能双击打开；用 `wfdb` 读取，可视化见 `code\step0_view_record.py`。

## 如何运行

```powershell
cd E:\repro_ecg
.\.venv\Scripts\Activate.ps1

python code\step1_build_beats.py
# 实验 A（按心搏随机；GPU 约 2 小时）
python code\step2_train_cnn.py --epochs 60 --folds-run 10 --out step2_noisy_full.json
# 实验 B（按病人划分；GPU 约 1 小时 50 分）
python code\step2b_subject_split.py --epochs 60 --folds-run 10 --out step2b_subject_split_full.json
# 画对照图（读取上面两份 json）
python code\step3_make_summary_plot.py
```

快速验证（1 折 × 3 轮，约 35 秒）：

```powershell
python code\step2_train_cnn.py --epochs 3 --folds-run 1 --out step2_smoke.json
python code\step2b_subject_split.py --epochs 3 --folds-run 1 --out step2b_smoke.json
```

所有脚本里的路径按 `E:\repro_ecg` 写死（相对脚本位置推导 ROOT），换目录时需改 `step1_build_beats.py` 顶部的 `BASE`。

## 未完成 / 已知限制

- **未做**论文 Table 4 的去噪版（db6 小波去噪 + 去基线漂移，论文 95.22%）——属可选加分项。
- 论文未给官方代码，本仓库为按论文文字**从零重写**的实现，细节取舍记录在报告中。
- 实验 B 仅 200 名病人（健康 52 人），每折测试集只有约 5 名健康受试者，逐折波动大。
- 本结果只说明「复现发现了什么」，不构成任何临床结论。
