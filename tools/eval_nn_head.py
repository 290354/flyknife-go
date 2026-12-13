"""网络头部质量诊断：value 头与 score 头在固定局面上到底有没有预测力。

背景（本项目最重要的一次诊断）：v7 数据集上，nn1 的 scoreMAE = 10.42、
corr(val, z) = **-0.061**，而 nn7 是 2.93 / **0.939**。对打结果 nn7 5:0
完胜 nn1——验证集 loss 看不出的东西，这个脚本一眼就能看出来。

**为什么还要打常量基线**：`--clamp 30` 把认输截断的标签全部压到 |score|=30
（v9_train 有 98.8% 的样本 |score| 恰好是 30），这时 MAE 不再度量“目差准不准”，
而是退化成 `60 × 符号错误率`。一个只会判胜负、幅度永远填 ±30 的“模型”
在这个数据集上 MAE 是 **0.000**，比任何真网络都好。所以本脚本会同时打印：

  * 真网络 MAE
  * 常量 ±30（完美符号）的 MAE —— **这是必须超过的下限**
  * 符号准确率及其等价 MAE
  * 预测值的分位数（看是否饱和在边缘 bin）

读法：若网络 MAE 与常量基线相差不到 1 目，说明 score 头在这个数据集上
**没有学到幅度信息**，别拿 MAE 当证据。要评幅度，得用未 clamp 的数据。

用法：
    python tools/eval_nn_head.py --net data/nn7_b10c128.pt \
        --data data/v7_train.npz --n 2000
    python tools/eval_nn_head.py --net data/nn11_b14c160.pt \
        --data data/v9_train.npz --n 2000
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def collect(data, n):
    """从 npz（单个或通配）里取前 n 个样本，返回 feats / z / score。"""
    if '*' in data:
        fs = sorted(glob.glob(data))
    else:
        fs = [data]
    feats, z, sc = [], [], []
    for f in fs:
        d = np.load(f)
        feats.append(d['feats'])
        z.append(d['z'])
        sc.append(d['score'])
        if sum(len(x) for x in z) >= n:
            break
    F = np.concatenate(feats)[:n].astype(np.float32)
    Z = np.concatenate(z)[:n]
    S = np.concatenate(sc)[:n]
    return F, Z, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    from flyknife.nn import Net, bin_centers
    import torch

    F, Z, S = collect(a.data, a.n)
    net = Net.load(a.net, device=a.device)
    print('网络 %s | 数据 %s | %d 样本'
          % (a.net, a.data, len(F)))

    out_v, out_s = [], []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(F), bs):
            x = torch.from_numpy(F[i:i + bs]).to(net.device)
            _, v, scv = net.module(x)
            out_v.append(v.float().cpu().numpy().reshape(-1))
            p = torch.softmax(scv.float(), dim=1)
            c = torch.from_numpy(bin_centers()).to(p.device)
            out_s.append((p * c).sum(dim=1).cpu().numpy())
    V = np.concatenate(out_v)
    SC = np.concatenate(out_s)

    corr_v = float(np.corrcoef(V, Z)[0, 1]) if V.std() > 1e-9 else 0.0
    corr_s = float(np.corrcoef(SC, S)[0, 1]) if SC.std() > 1e-9 else 0.0
    mae_s = float(np.abs(SC - S).mean())
    # value 头符号准确率：预测的胜负方向是否与 z 一致（|z|>0.1 才计）
    m = np.abs(Z) > 0.1
    acc = float(np.mean(np.sign(V[m]) == np.sign(Z[m]))) if m.any() else 0.0

    print('value : mean %+.3f  |val| 均值 %.3f  corr(val,z) %+.3f  方向准确率 %.1f%%'
          % (V.mean(), np.abs(V).mean(), corr_v, 100 * acc))
    print('score : mean %+.2f  MAE %.2f  corr(score,label) %+.3f'
          % (SC.mean(), mae_s, corr_s))
    print('标签  : z 均值 %+.3f  |z|=1 占比 %.3f  |score| 均值 %.1f'
          % (Z.mean(), float(np.mean(np.abs(Z) > 0.999)), np.abs(S).mean()))

    # ---- 常量基线：这个数据集上“只用符号、幅度恒为 30”能打多少 ----
    # 标签被 clamp 到 30 时，任何 MAE 都必须跟它比。见模块 docstring。
    const = np.where(S >= 0, 30.0, -30.0)
    mae_const = float(np.abs(const - S).mean())
    sat = float(np.mean(np.abs(S) > 29.9))
    sym_acc = float(np.mean(np.sign(SC) == np.sign(S)))
    print('-' * 62)
    print('标签饱和 : |score|>=30 占比 %.3f（越接近 1，MAE 越只是符号准确率的换算）'
          % sat)
    print('常量基线 : ±30 按真实符号 -> MAE %.3f' % mae_const)
    print('真网络   : MAE %.3f  -> 比基线%s %.3f 目'
          % (mae_s, '差' if mae_s >= mae_const else '好',
             abs(mae_s - mae_const)))
    print('符号准确率 %.3f -> 等价 MAE %.3f（60 × 错误率）'
          % (sym_acc, 60.0 * (1 - sym_acc)))
    if sat > 0.9:
        print('!! 该数据集 |score| 高度饱和（%.1f%%），**MAE 不能作为幅度能力证据**；'
              % (100 * sat))
        print('!! 要评幅度请用未 clamp 的数据（或 --clamp 36 以上）重跑。')
    # 预测值分位：饱和说明目差头在抄边缘 bin
    print('预测分位 : p10 %+.1f  p50 %+.1f  p90 %+.1f  |pred|>=29.9 占比 %.3f'
          % (np.percentile(SC, 10), np.median(SC), np.percentile(SC, 90),
             float(np.mean(np.abs(SC) > 29.9))))


if __name__ == '__main__':
    main()
