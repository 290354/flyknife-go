"""对打聚合 + 显著性（读 data/duel_*/g*.json）。

`duel_nn_mp.py` 自己也写 summary.json，但它的 n 只统计本次子进程启动后
新写的局；中断续跑时容易误读。这里独立扫目录里全部 g*.json，重算
胜率 / Wilson 95% 区间 / 双侧二项 p 值 / 平均目差，并支持把多个
duel 目录合并成一个（例如 v3 分两批生成）。

用法：
    python tools/duel_report.py data/duel_nn1vnn2
    python tools/duel_report.py data/duel_nn1vnn2 data/duel_nn1vnn3
"""
import glob
import json
import math
import os
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def binom_p(k, n):
    if n == 0:
        return 1.0

    def pmf(i):
        return math.comb(n, i) * 0.5 ** n
    obs = pmf(k)
    tail = sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-12)
    return min(1.0, tail)


def main():
    dirs = sys.argv[1:] or ['data/duel_nn1vnn2']
    rows = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, 'g*.json'))):
            with open(p, encoding='utf-8') as f:
                rows.append(json.load(f))
    # 同 seed 去重（续跑会覆盖同名文件，这里再兜一次）
    seen = {}
    for r in rows:
        seen[r['seed']] = r
    rows = list(seen.values())
    a = sum(1 for r in rows if r['winner'] == 'A')
    b = sum(1 for r in rows if r['winner'] == 'B')
    dr = sum(1 for r in rows if r['winner'] == 'draw')
    n = a + b
    if n == 0:
        print('没有有效对局'); return
    wr = a / n
    lo, hi = wilson(a, n)
    p = binom_p(a, n)
    print('目录 %s' % ', '.join(dirs))
    print('局数 %d（和棋 %d）  A 胜 %d  B 胜 %d' % (n, dr, a, b))
    print('A 胜率 %.1f%%  Wilson95%% [%.1f%%, %.1f%%]  二项 p=%.4f'
          % (100 * wr, 100 * lo, 100 * hi, p))
    # 目差（A 视角，需 black/white 都存在）
    ds = []
    for r in rows:
        if r.get('black') is None or r.get('white') is None:
            continue
        d = r['black'] - r['white']
        ds.append(d if r['a_black'] else -d)
    if ds:
        m = sum(ds) / len(ds)
        sd = math.sqrt(sum((x - m) ** 2 for x in ds) / max(1, len(ds) - 1))
        print('A 目差 %+.2f ± %.2f（sd %.1f）' % (m, 1.96 * sd / math.sqrt(len(ds)), sd))
    mv = [r.get('moves', 0) for r in rows]
    if mv:
        print('平均手数 %.0f' % (sum(mv) / len(mv)))
    # 分黑白
    for lbl, flag in (('A 执黑', True), ('A 执白', False)):
        s = [r for r in rows if r['a_black'] == flag and r['winner'] != 'draw']
        if s:
            w = sum(1 for r in s if r['winner'] == 'A')
            print('  %s：%d/%d = %.0f%%' % (lbl, w, len(s), 100 * w / len(s)))
    print('判定：%s' % ('A 显著更强' if lo > 0.5 else
                       ('B 显著更强' if hi < 0.5 else '无显著差异')))


if __name__ == '__main__':
    main()
