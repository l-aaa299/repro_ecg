# -*- coding: utf-8 -*-
"""
第 2 步：按论文 Table 2 搭 11 层 1D CNN，训练并评估（"带噪"版本，不做小波去噪）

用法（在 E:\\repro_ecg 目录下）：
    python code\\step2_train_cnn.py --epochs 3 --folds-run 1            # 先小跑验证
    python code\\step2_train_cnn.py --epochs 60 --folds-run 10          # 完整复现

论文信息（Acharya et al., Information Sciences 2017）：
    - 10 折交叉验证，按心搏随机划分
    - batch size = 10，60 epochs
    - 论文写的 "momentum = 3e-4, learning rate = 0.7" 两个值疑似写反；
      这里采用常规设置 lr = 1e-3（Adam 优化器），并在报告中如实记录。
    - 网络维度链: 651 -> 550 -> 275 -> 252 -> 126 -> 116 -> 58 -> 50 -> 25
      卷积核长度: 102, 24, 11, 9；LeakyReLU；MaxPool(2)
      通道数: 第一层 3，其后 10；展平 25*10=250 -> FC 30 -> 10 -> 2
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "processed")
DATA = os.path.join(DATA_DIR, "beats_noisy.npz")
RESULT_DIR = os.path.join(ROOT, "results")


class AcharyaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 3, kernel_size=102),
            nn.LeakyReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(3, 10, kernel_size=24),
            nn.LeakyReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(10, 10, kernel_size=11),
            nn.LeakyReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(10, 10, kernel_size=9),
            nn.LeakyReLU(),
            nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(10 * 25, 30),
            nn.LeakyReLU(),
            nn.Linear(30, 10),
            nn.LeakyReLU(),
            nn.Linear(10, 2),
        )

    def forward(self, x):
        # x: (B, 1, 651)
        x = self.features(x)
        return self.classifier(x)


def check_shapes(device):
    """打印每层输出形状，确认维度链 651->550->275->252->126->116->58->50->25"""
    print("===== 网络结构检查 =====")
    net = AcharyaCNN().to(device)
    x = torch.randn(2, 1, 651, device=device)
    with torch.no_grad():
        h = x
        for i, layer in enumerate(net.features):
            h = layer(h)
            if isinstance(layer, nn.Conv1d):
                print(f"  {layer.in_channels}->{layer.out_channels}, k={layer.kernel_size[0]}: 输出 {tuple(h.shape)}")
            elif isinstance(layer, nn.MaxPool1d):
                print(f"  MaxPool(2): 输出 {tuple(h.shape)}")
        out = net.classifier(h)
        print(f"  展平 -> {tuple(net.classifier[0](h).shape)} -> 全连接 -> {tuple(out.shape)}")
    n_params = sum(p.numel() for p in net.parameters())
    print(f"  总参数量: {n_params:,} (约 {n_params/1e4:.2f} 万)")
    print()
    return net


@torch.no_grad()
def evaluate(net, X_t, y_t, device, bs=512):
    net.eval()
    n = X_t.shape[0]
    preds = []
    for i in range(0, n, bs):
        xb = X_t[i:i + bs].unsqueeze(1)
        logits = net(xb)
        preds.append(logits.argmax(dim=1))
    pred = torch.cat(preds).cpu().numpy()
    y = y_t.cpu().numpy()
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    acc = (tp + tn) / max(len(y), 1)
    sen = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    return dict(acc=acc, sen=sen, spec=spec, ppv=ppv, tn=tn, fp=fp, fn=fn, tp=tp)


def train_one_fold(X_tr, y_tr, X_te, y_te, epochs, bs, lr, device, tag=""):
    net = AcharyaCNN().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    X_tr_t = torch.from_numpy(X_tr).float().to(device)
    y_tr_t = torch.from_numpy(y_tr).long().to(device)
    X_te_t = torch.from_numpy(X_te).float().to(device)
    y_te_t = torch.from_numpy(y_te).long().to(device)

    n = X_tr_t.shape[0]
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=device)
        running = 0.0
        steps = 0
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            xb = X_tr_t[idx].unsqueeze(1)
            yb = y_tr_t[idx]
            opt.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item()
            steps += 1
        tr_m = evaluate(net, X_tr_t[:5000], y_tr_t[:5000], device)
        te_m = evaluate(net, X_te_t, y_te_t, device)
        print(f"  [{tag}] epoch {ep:2d}/{epochs}  训练loss={running/max(steps,1):.4f} "
              f"训练acc={tr_m['acc']*100:.2f}%  测试acc={te_m['acc']*100:.2f}%  "
              f"测试SEN={te_m['sen']*100:.2f}% 测试SPEC={te_m['spec']*100:.2f}%  "
              f"用时{time.time()-t0:.1f}s")
    return te_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--folds-run", type=int, default=10, help="只跑前 N 折（快速验证用）")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-samples", type=int, default=0, help="只取前 N 个样本（0=全部）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", type=str, default="beats_noisy.npz",
                    help="data/processed 下的 npz 文件名（如 beats_denoised.npz）")
    ap.add_argument("--out", type=str, default="step2_noisy_results.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"计算设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "  [CPU, 会慢很多]"))
    print("注意: 论文写的 lr=0.7 / momentum=3e-4 疑似写反，这里用 Adam lr=%.1e, batch=%d" % (args.lr, args.batch_size))
    print()

    check_shapes(device)

    data_path = args.data if os.path.isabs(args.data) else os.path.join(DATA_DIR, args.data)
    print(f"数据文件: {data_path}")
    d = np.load(data_path, allow_pickle=True)
    X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
    if args.max_samples and args.max_samples < len(y):
        idx = np.random.permutation(len(y))[:args.max_samples]
        idx.sort()
        X, y = X[idx], y[idx]
    paper_ref = 95.22 if "denoised" in os.path.basename(data_path) else 93.53
    print(f"样本数: {len(y):,}  正常(0): {int((y==0).sum()):,}  心梗(1): {int((y==1).sum()):,}")
    print(f"对照: 论文对应版本准确率 {paper_ref:.2f}%；全猜心梗基线准确率 = {y.mean()*100:.2f}%")
    print()

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(X, y))[:args.folds_run]

    results = []
    tot = dict(tn=0, fp=0, fn=0, tp=0)
    t_all = time.time()
    for fi, (tr, te) in enumerate(folds, 1):
        m = train_one_fold(X[tr], y[tr], X[te], y[te], args.epochs, args.batch_size,
                           args.lr, device, tag=f"fold{fi}")
        results.append(m)
        for k in tot:
            tot[k] += m[k]
        print()

    accs = [r["acc"] for r in results]
    print("===== 结果汇总 =====")
    for i, r in enumerate(results, 1):
        print(f"  折 {i}: acc={r['acc']*100:.2f}%  SEN={r['sen']*100:.2f}%  SPEC={r['spec']*100:.2f}%  "
              f"PPV={r['ppv']*100:.2f}%  混淆矩阵 TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}")
    print(f"平均准确率: {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%  (论文: {paper_ref:.2f}%)")
    if len(folds) > 1:
        acc_tot = (tot["tp"] + tot["tn"]) / max(sum(tot.values()), 1)
        print(f"合并混淆矩阵: 总计 acc={acc_tot*100:.2f}%  TN={tot['tn']} FP={tot['fp']} FN={tot['fn']} TP={tot['tp']}")
    print(f"总耗时 {time.time()-t_all:.1f}s")

    os.makedirs(RESULT_DIR, exist_ok=True)
    out_path = os.path.join(RESULT_DIR, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), folds=results,
                       mean_acc=float(np.mean(accs)), std_acc=float(np.std(accs))), f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {out_path}")


if __name__ == "__main__":
    main()
