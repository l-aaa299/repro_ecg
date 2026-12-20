"""
step0_view_record.py —— 把一条 PTBDB 记录画出来看（.dat 是二进制原始数据，直接点开当然不行）

运行：python code\step0_view_record.py
输出：preview_patient001.png + 终端打印头文件信息
"""
import os
import numpy as np
import wfdb
import matplotlib
matplotlib.use("Agg")            # 不弹窗，直接存图片（想弹窗可改成 TkAgg 后 plt.show()）
import matplotlib.pyplot as plt

BASE = r"E:/repro_ecg/data/ptbdb-1.0.0/ptb-diagnostic-ecg-database-1.0.0"
OUT = r"E:/repro_ecg/preview_patient001.png"

# ---------- 1. 头文件（.hea）其实是纯文本，可以直接记事本打开 ----------
hea = os.path.join(BASE, "patient001", "s0010_re.hea")
print("===== patient001/s0010_re.hea 前 5 行（纯文字，可直接记事本看）=====")
with open(hea, encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        if i < 5:
            print(line.rstrip())
        if i > 60:
            break

# ---------- 2. 用 wfdb 读 .dat/.xyz 里的数字 ----------
rec = wfdb.rdrecord(os.path.join(BASE, "patient001", "s0010_re"))
print("\n信号矩阵 p_signal 的形状:", rec.p_signal.shape, "（38400 个采样点 × 15 路导联）")
print("导联名:", rec.sig_name)
print("采样率:", rec.fs, "Hz")
fs = rec.fs

# 12 个常规导联存在 .dat 里，3 个 Frank 导联 (vx,vy,vz) 存在 .xyz 里
idx_ii = rec.sig_name.index("ii")
ecg = rec.p_signal[:, idx_ii]        # 论文只用 lead II

# ---------- 3. 找 R 峰（顺便画上）——只用前 6 秒看清楚 ----------
from wfdb.processing import gqrs_detect
peaks = gqrs_detect(sig=ecg - np.median(ecg), fs=fs)

t_all = np.arange(len(ecg)) / fs
t = t_all[:int(6 * fs)]              # 只看前 6 秒
fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))

ax = axes[0]
ax.plot(t, ecg[:len(t)], color="tab:blue", lw=0.8)
p6 = peaks[peaks < len(t)]
ax.plot(t_all[p6], ecg[p6], "rv", ms=5, label="R peaks (gqrs)")
ax.set_title("patient001 / s0010_re — lead II, first 6 seconds")
ax.set_xlabel("time (s)")
ax.set_ylabel("amplitude (mV)")
ax.legend(loc="upper right", fontsize=8)

ax = axes[1]
ax.plot(t_all, ecg, color="tab:green", lw=0.5)
ax.set_title(f"whole record ({len(ecg)/fs:.1f} s, {len(peaks)} R peaks detected)")
ax.set_xlabel("time (s)")
ax.set_ylabel("amplitude (mV)")

plt.tight_layout()
plt.savefig(OUT, dpi=130)
print("\n已保存图片:", OUT)

# ---------- 4. 看一个切好的 651 点心搏 ----------
p = peaks[2]
beat = ecg[p - 250:p + 401]
beat = (beat - beat.mean()) / beat.std()
print("一个心搏的形状:", beat.shape, " 均值/标准差 (Z-score后):", round(beat.mean(), 3), round(beat.std(), 3))
