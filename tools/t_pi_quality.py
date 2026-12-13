"""直接量 v2 数据的策略标签质量（只读 npz，不占 GPU）。

要回答的问题：v2 的 π 到底是不是"复读先验"？

三个指标：
  1. π 的熵 / 有效候选数 exp(H)。搜索有分辨力时应该是"少数几手吃掉
     大部分质量"，但**位置要对**——所以还要看 2。
  2. π 的 top1 与该局面网络先验 top1 是否一致。若一致率极高，说明
     搜索没改变选择，π ≈ 先验。
  3. π 的 top1 与"手写模式表先验" top1 的一致性。若这个比 2 还高，
     说明标签长的是手写启发式的形状（v2 的 nn_blend=0.3 就该背锅）。

对照组：nn1.npz（老数据，同一套先验）与 v2。
"""
import sys
import numpy as np


def eff_cands(pi):
    p = pi.astype(np.float64)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
    h = -(p * np.log(np.maximum(p, 1e-12))).sum(1)
    return float(np.exp(h).mean()), float(h.mean())


def topk_mass(pi, k):
    p = pi.astype(np.float64)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-9)
    s = np.sort(p, axis=1)[:, ::-1]
    return float(s[:, :k].sum(1).mean())


def load(path):
    d = np.load(path)
    return d['feats'], d['pi'], d['z']


def main():
    from flyknife.nn import Net
    net = Net.load('data/nn1_b10c128.pt')

    v2path = sys.argv[1] if len(sys.argv) > 1 else 'data/v2.npz'
    for tag, path, n in (('nn1', 'data/nn1.npz', 4000),
                         ('v2', v2path, 4000)):
        try:
            f, pi, z = load(path)
        except FileNotFoundError:
            print('%-4s 缺文件 %s，跳过' % (tag, path))
            continue
        if len(f) > n:
            idx = np.random.RandomState(0).choice(len(f), n, replace=False)
            f, pi, z = f[idx], pi[idx], z[idx]
        e, h = eff_cands(pi)
        print('%-4s N=%5d  有效候选 exp(H)=%.2f (H=%.2f)  '
              'top1质量=%.3f top3=%.3f top5=%.3f'
              % (tag, len(f), e, h, topk_mass(pi, 1), topk_mass(pi, 3),
                 topk_mass(pi, 5)))
        # 网络先验 top1
        logp, val, sc = net.forward_batch(f.astype(np.float32))
        pred = logp.argmax(1)
        pi_top = pi.argmax(1)
        agree = float((pred == pi_top).mean())
        # 非 pass 子集
        m = pi_top != 81
        agree_np = float((pred[m] == pi_top[m]).mean()) if m.any() else 0.0
        print('       π top1 == 网络先验 top1 : %.1f%%  (非pass %.1f%%, '
              'pass 占比 %.1f%%)'
              % (agree * 100, agree_np * 100, (1 - m.mean()) * 100))
        print('       z 均值 %+.3f  |z| 均值 %.2f  和局率 %.1f%%'
              % (z.mean(), np.abs(z).mean(), float((np.abs(z) < 0.02).mean()) * 100))


if __name__ == '__main__':
    main()
