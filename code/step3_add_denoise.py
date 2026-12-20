# -*- coding: utf-8 -*-
"""
第 3 步（补论文 Table 4）：db6 小波去噪 + 去基线漂移，重新切心搏
对应论文：Acharya et al., Information Sciences 2017, Section 3.1
  - 用 Daubechies 6 (db6) 小波对整条 lead II 做去噪并去除基线漂移
  - 然后在去噪后的信号上做 R 峰检测（论文原文：denoise -> Pan-Tompkins）
  - 仍然：去掉首尾心搏、前 250 + 后 400 = 651 点、Z-score

论文未写明：小波分解层数、阈值规则、阈值函数。本脚本取常用且保守的参数：
  - 分解层数 9（1000 Hz 下第 9 层近似系数对应 0~0.98 Hz，恰好覆盖基线漂移）
  - 第 9 层近似系数置零（去基线漂移）
  - 各层细节系数用通用阈值 sigma*sqrt(2*ln(N)) 做软阈值（sigma 由最细层 cD1 的 MAD 估计）
这些选择会如实写入复现报告。

运行：python code\\step3_add_denoise.py
输出：data\\processed\\beats_denoised.npz  (X, y, groups, recs)
      results\\denoise_preview.png       （抽一条记录做去噪前后对照）
"""
import os
import time

import numpy as np
import pywt
import wfdb
from wfdb.processing import gqrs_detect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data", "ptbdb-1.0.0", "ptb-diagnostic-ecg-database-1.0.0")
OUT_DIR = os.path.join(ROOT, "data", "processed")
RES_DIR = os.path.join(ROOT, "results")

BEFORE, AFTER = 250, 400
LEAD = "ii"
WAVELET = "db6"
LEVEL = 9
THRESH_MODE = "soft"


def denoise_ecg(sig, wavelet=WAVELET, level=LEVEL, mode=THRESH_MODE):
    """db6 小波去噪 + 去基线漂移，返回 (重构信号, 阈值, sigma)。"""
    x = sig.astype(np.float64)
    x = x - x.mean()
    coeffs = pywt.wavedec(x, wavelet, level=level)
    # coeffs = [cA_level, cD_level, ..., cD_1]；cD1 在最后
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2.0 * np.log(len(x)))
    # 近似系数置零 -> 去基线；细节系数软阈值 -> 去高频噪声
    new_coeffs = [np.zeros_like(coeffs[0])]
    new_coeffs += [pywt.threshold(c, thr, mode=mode) for c in coeffs[1:]]
    rec = pywt.waverec(new_coeffs, wavelet)
    return rec[:len(x)], thr, sigma


def build():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    records = [l.strip() for l in open(os.path.join(BASE, "RECORDS")) if l.strip()]
    controls = [l.strip() for l in open(os.path.join(BASE, "CONTROLS")) if l.strip()]
    control_pts = {r.split("/")[0] for r in controls}

    labeled = []
    mi_pts = set()
    for r in records:
        pt = r.split("/")[0]
        if pt in control_pts:
            labeled.append((r, 0, pt))
            continue
        head = open(os.path.join(BASE, r + ".hea"), errors="ignore").read().lower()
        if "reason for admission: myocardial infarction" in head:
            labeled.append((r, 1, pt))
            mi_pts.add(pt)

    print(f"筛出: 心梗 {len(mi_pts)} 人 / 健康 {len(control_pts)} 人 = {len(mi_pts)+len(control_pts)} 人")
    print(f"可用记录 {len(labeled)} 条  小波={WAVELET} 层数={LEVEL} 软阈值")
    print()

    X, Y, G, R = [], [], [], []
    n_fail = 0
    thr_list = []
    preview = None
    for i, (rec_name, y, pt) in enumerate(labeled, 1):
        try:
            rec = wfdb.rdrecord(os.path.join(BASE, rec_name))
            raw = rec.p_signal[:, rec.sig_name.index(LEAD)].astype(np.float64)
        except Exception as e:
            n_fail += 1
            print("  读取失败", rec_name, e)
            continue
        if not np.isfinite(raw).all():
            n_fail += 1
            continue

        den, thr, sigma = denoise_ecg(raw)
        thr_list.append(thr)

        # 在去噪后的信号上检测 R 峰（论文流程）
        peaks = gqrs_detect(sig=den - np.median(den), fs=1000)
        peaks = peaks[1:-1]

        if preview is None and rec_name == "patient001/s0010_re":
            preview = (raw, den, peaks)

        for p in peaks:
            s, e = p - BEFORE, p + AFTER + 1
            if s < 0 or e > len(den):
                continue
            beat = den[s:e]
            std = beat.std()
            if std == 0:
                continue
            beat = (beat - beat.mean()) / std
            X.append(beat.astype(np.float32))
            Y.append(y)
            G.append(pt)
            R.append(rec_name)

        if i % 50 == 0:
            print(f"  {i}/{len(labeled)} 条记录, 已切出 {len(X)} 个心搏")

    X = np.stack(X)
    Y = np.array(Y, dtype=np.int8)
    G = np.array(G)
    R = np.array(R)
    out_path = os.path.join(OUT_DIR, "beats_denoised.npz")
    np.savez_compressed(out_path, X=X, y=Y, groups=G, recs=R)

    print("\n===== 完成 =====")
    print("X:", X.shape, " y:", Y.shape)
    print(f"正常心搏: {(Y==0).sum():6d}   (论文 10,546, 带噪版复现 {(np.load(os.path.join(OUT_DIR,'beats_noisy.npz'))['y']==0).sum():,})")
    print(f"心梗心搏: {(Y==1).sum():6d}   (论文 40,182)")
    print(f"合计:     {len(Y):6d}")
    print(f"阈值 thr 中位数 {np.median(thr_list):.3f}，范围 {np.min(thr_list):.3f}~{np.max(thr_list):.3f}")
    print(f"失败记录: {n_fail}")
    print("已保存:", out_path)

    # ---------- 预览图：一条记录去噪前后 ----------
    if preview is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        for name in ["Microsoft YaHei", "SimHei"]:
            try:
                font_manager.findfont(name, fallback_to_default=False)
                plt.rcParams["font.sans-serif"] = [name]
                break
            except Exception:
                pass
        plt.rcParams["axes.unicode_minus"] = False

        raw, den, peaks = preview
        fs = 1000
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.2))
        t = np.arange(0, 6 * fs) / fs
        axes[0].plot(t, raw[:6 * fs], color="#9aa0a6", lw=0.8, label="raw")
        axes[0].plot(t, den[:6 * fs], color="#d62728", lw=1.0, label="db6 denoised")
        p6 = peaks[peaks < 6 * fs]
        axes[0].plot(p6 / fs, den[p6], "^", color="#1f77b4", ms=4, label="R peaks (denoised)")
        axes[0].set_title("patient001/s0010_re  lead II 前 6 秒：原始 vs db6 去噪")
        axes[0].set_xlabel("time (s)")
        axes[0].set_ylabel("mV")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].grid(alpha=0.25)

        # 选前 20 个 R 峰，取出 raw/den 的 651 点心搏并叠加
        k = 0
        for p in peaks:
            s, e = p - BEFORE, p + AFTER + 1
            if s < 0 or e > len(raw):
                continue
            rb = raw[s:e]
            db = den[s:e]
            rb = (rb - rb.mean()) / (rb.std() + 1e-9)
            db = (db - db.mean()) / (db.std() + 1e-9)
            axes[1].plot(rb, color="#9aa0a6", lw=0.7, alpha=0.5,
                         label="raw beats" if k == 0 else None)
            axes[1].plot(db, color="#d62728", lw=0.9, alpha=0.8,
                         label="denoised beats" if k == 0 else None)
            k += 1
            if k >= 20:
                break
        axes[1].set_title("前 20 个心搏（各自 Z-score）：去噪没有削掉 QRS/P/T 形态")
        axes[1].set_xlabel("sample (R peak at 250)")
        axes[1].set_ylabel("z-score")
        axes[1].legend(loc="upper right", fontsize=8)
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        png = os.path.join(RES_DIR, "denoise_preview.png")
        fig.savefig(png, dpi=130)
        plt.close(fig)
        print("预览图:", png)


if __name__ == "__main__":
    t0 = time.time()
    build()
    print(f"总耗时 {time.time()-t0:.1f}s")
