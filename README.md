# 心肌梗死心电检测 CNN 论文复现（PTBDB）

> 复现对象：Acharya U.R., Fujita H., Oh S.L., Hagiwara Y., Tan J.H., Adam M.
> *Application of deep convolutional neural network for automated detection of myocardial infarction using ECG signals.*
> **Information Sciences** 415–416 (2017) 190–198.
>
> 完整分析与结论见 **[REPRODUCTION_REPORT.md](REPRODUCTION_REPORT.md)**。

## 结果速览

| 实验 / 来源 | 数据 | 划分方式 | 准确率（合并） | 10 折均值 ± 标准差 | SEN | SPEC |
|---|---|---|---:|---:|---:|---:|
| 基线：全猜「心梗」 | 带噪 | — | 83.32% | — | 100% | 0% |
| 本复现 B | 带噪 | **按病人**（严格） | **86.08%** | 85.91% ± 5.06% | 93.77% | 47.65% |
| 本复现 B | db6 去噪 | **按病人**（严格） | **81.76%** | 80.90% ± 6.58% | 90.97% | 36.02% |
| 论文 Table 3 | 带噪 | 按心搏随机 | 93.53% | — | 93.71% | 92.83% |
| **本复现 A** | 带噪 | 按心搏随机（论文口径） | **99.75%** | 99.75% ± 0.33% | 99.92% | 98.91% |
| 论文 Table 4 | db6 去噪 | 按心搏随机 | 95.22% | — | 95.49% | 94.19% |
| **本复现 A** | db6 去噪 | 按心搏随机（论文口径） | **99.81%** | 99.81% ± 0.15% | 99.90% | 99.37% |

一句话结论：论文的方法（11 层 1D CNN）和两张结果表（带噪 / db6 去噪）都能复现；但按心搏随机划分会让同一病人的心跳在训练/测试间泄漏，成绩虚高（99.75% / 99.81%）。按病人划分后准确率只有 86.08%（带噪）和 81.76%（去噪），去噪甚至低于「全猜心梗」基线 83.25%——在本复现的设置下，去噪没有改善对陌生病人的泛化。

> 注：去噪版基线按 61,672 个心搏中 MI 占比 83.25% 计（与带噪版 83.32% 略有差异）。去噪版 B 的分折与带噪版 B 不是同一组折（心搏总数略变），且只跑了一个随机种子，4.3 个百分点的差距应视为提示性结果而非精确的配对效应。

![结果对照图](results/summary_comparison.png)

## 目录结构

```
E:\repro_ecg\
├─ code\
│  ├─ step0_view_record.py          # 读一条 .hea/.dat 并画 lead II 波形（预览用）
│  ├─ step1_build_beats.py          # 筛 200 人 → 切 651 点心搏 → data\processed\beats_noisy.npz
│  ├─ step2_train_cnn.py            # 实验 A：按心搏随机 10 折 × 60 轮（支持 --data）
│  ├─ step2b_subject_split.py       # 实验 B：按病人划分 10 折 × 60 轮（支持 --data）
│  ├─ step3_add_denoise.py          # db6 小波去噪 + 去基线 → beats_denoised.npz + 去噪预览图
│  └─ step3_make_summary_plot.py    # 汇总四份结果 json，画 results\summary_comparison.png
├─ data\
│  ├─ ptbdb-1.0.0\ptb-diagnostic-ecg-database-1.0.0\   # 原始 PTBDB（约 1.7 GB）
│  └─ processed\
│     ├─ beats_noisy.npz            # 带噪：X(61936,651), y, groups, recs
│     └─ beats_denoised.npz         # 去噪：X(61672,651), y, groups, recs
├─ results\
│  ├─ step2_noisy_full.json              # A 带噪
│  ├─ step2b_subject_split_full.json     # B 带噪
│  ├─ step3_denoised_A_full.json         # A 去噪
│  ├─ step3_denoised_B_full.json         # B 去噪
│  ├─ step2_full.log / step2b_full.log
│  ├─ step3_denoised_A_full.log / step3_denoised_B_full.log
│  ├─ summary_comparison.png
│  ├─ denoise_preview.png                # 一条记录去噪前后波形对照
│  └─ *_smoke.json                       # 小跑验证结果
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

# 1) 切带噪心搏
python code\step1_build_beats.py

# 2) 生成 db6 去噪心搏（论文未写明的参数见脚本开头；会同时输出 results\denoise_preview.png）
python code\step3_add_denoise.py

# 3) 带噪版：实验 A（按心搏随机，GPU 约 2 小时）与实验 B（按病人划分，GPU 约 1 小时 50 分）
python code\step2_train_cnn.py --epochs 60 --folds-run 10 --out step2_noisy_full.json
python code\step2b_subject_split.py --epochs 60 --folds-run 10 --out step2b_subject_split_full.json

# 4) 去噪版：同样两个实验，只需加 --data beats_denoised.npz
python code\step2_train_cnn.py --data beats_denoised.npz --epochs 60 --folds-run 10 --out step3_denoised_A_full.json
python code\step2b_subject_split.py --data beats_denoised.npz --epochs 60 --folds-run 10 --out step3_denoised_B_full.json

# 5) 画对照图（读取上面四份 json）
python code\step3_make_summary_plot.py
```

快速验证（1 折 × 3 轮，约 35 秒/次，共四次）：

```powershell
python code\step2_train_cnn.py --epochs 3 --folds-run 1 --out step2_smoke.json
python code\step2b_subject_split.py --epochs 3 --folds-run 1 --out step2b_smoke.json
python code\step2_train_cnn.py --data beats_denoised.npz --epochs 3 --folds-run 1 --out step3_denoised_A_smoke.json
python code\step2b_subject_split.py --data beats_denoised.npz --epochs 3 --folds-run 1 --out step3_denoised_B_smoke.json
```

所有脚本里的路径按 `E:\repro_ecg` 写死（相对脚本位置推导 ROOT），换目录时需改 `step1_build_beats.py` 顶部的 `BASE`。

## 已知限制

- 论文未给官方代码，也未写清 db6 去噪的层数、阈值规则和阈值函数；本复现取「db6、9 层、cA9 置零去基线、通用阈值软阈值」这一组固定设置，未做参数搜索，不能排除换参数后去噪版结果不同。
- 论文未给官方代码，本仓库为按论文文字**从零重写**的实现，细节取舍记录在报告 §2、§5 中。
- 实验 B 仅 200 名病人（健康 52 人），每折测试集只有约 5 名健康受试者；只跑了一个随机种子，逐折波动大。去噪版 B 与带噪版 B 的分折不是同一组，两组差距不是严格配对比较。
- 本结果只说明「复现发现了什么」，不构成任何临床结论。
