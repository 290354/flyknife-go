"""合并/拼接多个自对弈 npz（样本级 concat）。

用途：v2（200p、blend 0.3，91k 样本）与 v3（600p、blend 0.12，目标分布更干净）
拼成一份更大的训练集，看"数据量"与"目标质量"哪个更值钱——这是本项目的
标准做法：任何配方改动都要用对打判定，而不是看验证集指标。

用法：
    python tools/concat_npz.py --out data/v23.npz data/v2.npz data/v3.npz
"""
import argparse
import os

import numpy as np

KEYS = ('feats', 'pi', 'z', 'score')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-samples', type=int, default=0)
    ap.add_argument('srcs', nargs='+')
    a = ap.parse_args()

    parts = {k: [] for k in KEYS}
    for src in a.srcs:
        d = np.load(src)
        n = len(d['z'])
        print('%-24s %7d 样本  z均值 %+.3f' % (os.path.basename(src), n,
                                              float(d['z'].mean())))
        for k in KEYS:
            parts[k].append(d[k])
    out = {k: np.concatenate(parts[k], axis=0) for k in KEYS}
    n = len(out['z'])
    if a.max_samples and n > a.max_samples:
        rng = np.random.default_rng(0)
        idx = rng.permutation(n)[:a.max_samples]
        out = {k: out[k][idx] for k in KEYS}
        n = len(out['z'])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    np.savez_compressed(a.out, **out)
    print('-> %s  %d 样本  z均值 %+.3f' % (a.out, n, float(out['z'].mean())))


if __name__ == '__main__':
    main()
