# -*- coding: utf-8 -*-
"""
第 2b 步（对照实验 B）：「按病人划分」的心梗检测

和 step2 唯一的区别：划分训练/测试集时以「病人」为单位，同一个病人的所有心搏
只能全部进训练集，或全部进测试集（论文是按「心搏」随机分的，同一病人的其他心搏
会漏进测试集，成绩会虚高）。这里用 StratifiedGroupKFold 按 groups(=patientXXX) 分折。

用法（E:\\repro_ecg 目录下）：
    python code\\step2b_subject_split.py --epochs 3 --folds-run 1     # 小跑 1 折验证
    python code\\step2b_subject_split.py --epochs 60 --folds-run 10   # 完整 10 折
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from step2_train_cnn import DATA_DIR, RESULT_DIR, train_one_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--folds-run", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=str, default="beats_noisy.npz",
                    help="data/processed 下的 npz 文件名（如 beats_denoised.npz）")
    ap.add_argument("--out", type=str, default="step2b_subject_split.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"计算设备: {device}")
    print("划分方式: 按病人 (subject-wise) —— 同一病人的心搏不会同时出现在训练和测试里")
    print()

    data_path = args.data if os.path.isabs(args.data) else os.path.join(DATA_DIR, args.data)
    print(f"数据文件: {data_path}")
    d = np.load(data_path, allow_pickle=True)
    X, y, groups = d["X"].astype(np.float32), d["y"].astype(np.int64), d["groups"]
    patients = np.unique(groups)
    n_mi = len(np.unique(groups[y == 1]))
    n_ok = len(np.unique(groups[y == 0]))
    print(f"病人总数: {len(patients)}  其中心梗: {n_mi}  健康: {n_ok}")
    print(f"心搏总数: {len(y):,}  正常: {int((y==0).sum()):,}  心梗: {int((y==1).sum()):,}")
    print()

    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(sgkf.split(X, y, groups))[:args.folds_run]

    results = []
    tot = dict(tn=0, fp=0, fn=0, tp=0)
    t_all = time.time()
    for fi, (tr, te) in enumerate(folds, 1):
        # 安全检查：训练集和测试集不能有同一个病人
        overlap = set(groups[tr].tolist()) & set(groups[te].tolist())
        assert not overlap, f"划分有泄漏: {overlap}"
        ntr_p = len(set(groups[tr].tolist()))
        nte_p = len(set(groups[te].tolist()))
        print(f"折 {fi}: 训练 {len(tr):,} 心搏/{ntr_p} 人 (MI {int((y[tr]==1).sum()):,} / 正常 {int((y[tr]==0).sum()):,}) | "
              f"测试 {len(te):,} 心搏/{nte_p} 人 (MI {int((y[te]==1).sum()):,} / 正常 {int((y[te]==0).sum()):,})")
        if len(te) > 0:
            base = float((y[te] == 1).mean())
            print(f"  本折测试集「全猜心梗」基线准确率 = {base*100:.2f}%")
        m = train_one_fold(X[tr], y[tr], X[te], y[te], args.epochs, args.batch_size,
                           args.lr, device, tag=f"fold{fi}")
        results.append(m)
        for k in tot:
            tot[k] += m[k]
        print()

    accs = [r["acc"] for r in results]
    print("===== 结果汇总 (按病人划分) =====")
    for i, r in enumerate(results, 1):
        print(f"  折 {i}: acc={r['acc']*100:.2f}%  SEN={r['sen']*100:.2f}%  SPEC={r['spec']*100:.2f}%  "
              f"PPV={r['ppv']*100:.2f}%  TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}")
    print(f"平均准确率: {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")
    if len(folds) > 1:
        acc_tot = (tot["tp"] + tot["tn"]) / max(sum(tot.values()), 1)
        print(f"合并混淆矩阵: acc={acc_tot*100:.2f}%  TN={tot['tn']} FP={tot['fp']} FN={tot['fn']} TP={tot['tp']}")
    print(f"总耗时 {time.time()-t_all:.1f}s")

    os.makedirs(RESULT_DIR, exist_ok=True)
    out_path = os.path.join(RESULT_DIR, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), folds=results,
                       mean_acc=float(np.mean(accs)), std_acc=float(np.std(accs))), f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()
