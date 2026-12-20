"""
第一步：PTBDB 原始数据 -> 论文的 200 个人 -> 切成 651 点心搏 -> 保存 X/y/groups

对应论文：Acharya et al., Information Sciences 2017
  - 只用 lead II，1000 Hz
  - 148 个心梗病人 + 52 个健康对照
  - 以 R 峰为基准：前 250 点 + R 峰 1 点 + 后 400 点 = 651 点
  - 每条记录去掉第一个和最后一个心搏
  - 每个心搏做 Z-score

运行：python code\step1_build_beats.py
输出：data\processed\beats_noisy.npz  (X, y, groups, recs)
"""
import os
import numpy as np
import wfdb
from wfdb.processing import gqrs_detect

BASE = r"E:/repro_ecg/data/ptbdb-1.0.0/ptb-diagnostic-ecg-database-1.0.0"
OUT_DIR = r"E:/repro_ecg/data/processed"
BEFORE, AFTER = 250, 400          # 250 + 1 + 400 = 651 个采样点
LEAD = "ii"

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- 1. 读 RECORDS 和 CONTROLS ----------
records = [l.strip() for l in open(os.path.join(BASE, "RECORDS")) if l.strip()]
controls = [l.strip() for l in open(os.path.join(BASE, "CONTROLS")) if l.strip()]
control_pts = {r.split("/")[0] for r in controls}
print(f"RECORDS {len(records)} 条, CONTROLS {len(controls)} 条 -> {len(control_pts)} 个健康人")

# ---------- 2. 给每条记录定标签：1=心梗, 0=健康, None=不用 ----------
labeled = []                                  # [(记录名, 标签, 病人)]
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
print(f"可用记录 {len(labeled)} 条 (心梗 {sum(1 for _,y,_ in labeled if y==1)} + 健康 {sum(1 for _,y,_ in labeled if y==0)})")

# ---------- 3. 逐条记录检 R 峰、切心搏 ----------
X, Y, G, R = [], [], [], []
n_fail = 0
for i, (rec_name, y, pt) in enumerate(labeled, 1):
    try:
        rec = wfdb.rdrecord(os.path.join(BASE, rec_name))
        sig = rec.p_signal[:, rec.sig_name.index(LEAD)].astype(np.float64)
    except Exception as e:
        n_fail += 1
        print("  读取失败", rec_name, e)
        continue
    if not np.isfinite(sig).all():          # 有 NaN 的记录跳过（基本不会遇到）
        n_fail += 1
        continue

    peaks = gqrs_detect(sig=sig - np.median(sig), fs=1000)
    peaks = peaks[1:-1]                      # 去掉每条记录的第一个和最后一个心搏

    beat_cnt = 0
    for p in peaks:
        s, e = p - BEFORE, p + AFTER + 1     # 651 点
        if s < 0 or e > len(sig):
            continue
        beat = sig[s:e]
        std = beat.std()
        if std == 0:
            continue
        beat = (beat - beat.mean()) / std    # Z-score
        X.append(beat.astype(np.float32))
        Y.append(y)
        G.append(pt)                         # 记住这个人，后面按人分训练/测试用
        R.append(rec_name)
        beat_cnt += 1

    if i % 50 == 0:
        print(f"  {i}/{len(labeled)} 条记录, 已切出 {len(X)} 个心搏")

# ---------- 4. 保存 + 汇报 ----------
X = np.stack(X)
Y = np.array(Y, dtype=np.int8)
G = np.array(G)
R = np.array(R)
np.savez_compressed(os.path.join(OUT_DIR, "beats_noisy.npz"), X=X, y=Y, groups=G, recs=R)

print("\n===== 完成 =====")
print("X:", X.shape, " y:", Y.shape)
print(f"正常心搏: {(Y==0).sum():6d}   (论文 10,546)")
print(f"心梗心搏: {(Y==1).sum():6d}   (论文 40,182)")
print(f"合计:     {len(Y):6d}   (论文 50,728)")
print(f"失败记录: {n_fail}")
print("已保存:", os.path.join(OUT_DIR, "beats_noisy.npz"))
