"""NN 对 NN 的多进程对打（带显著性检验）。

为什么不用 `mp.Pool`：Windows 下本项目实测会崩（`OSError: [WinError 87]`）。
这里沿用 `gen_v2.py` 的做法——父进程只负责拉起 N 个完全独立的子进程，
每个子进程跑一段 seed 区间、每局写一个 JSON，父进程最后聚合统计。

用法：
    python tools/duel_nn_mp.py --a data/nn1_b10c128.pt --b data/nn2_b10c128.pt \
        --games 40 --playouts 200 --procs 4 --tag nn1vnn2

统计口径：黑白交替（偶数局 A 执黑），和棋不计入分母。输出胜率、
Wilson 95% 区间、二项检验 p 值（H0: 50%）。9 路盘 n<40 的胜率结论
不可信，这是本项目反复踩过的坑（见 README 教训 5）。
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

CHILD = r'''
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import flyknife.engine as E
_o = E.Agent.__init__
def _p(self, *a, **k):
    k.setdefault('batch', 64)
    k.setdefault('topk', 48)
    _o(self, *a, **k)
E.Agent.__init__ = _p
from flyknife.board import BLACK
from flyknife.engine import Agent
from flyknife.nn import Net
from flyknife.tournament import play_one

seed0, n, pa, pb, apath, bpath, outdir, blend, valpha = sys.argv[1:10]
seed0, n, pa, pb = int(seed0), int(n), int(pa), int(pb)
blend, valpha = float(blend), float(valpha)
rt = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
netA = Net.load(apath, device='cuda')
netB = Net.load(bpath, device='cuda') if bpath and bpath != apath else netA
for i in range(n):
    seed = seed0 + i
    path = os.path.join(outdir, 'g%06d.json' % seed)
    if os.path.exists(path):
        continue
    t = time.perf_counter()
    a_black = (seed % 2 == 0)
    A = Agent(playouts=pa, seed=seed * 13 + 1, mode='hidden', name='A',
              net=netA, nn_blend=blend, value_alpha=valpha, batch=64, topk=48,
              resign_threshold=(rt if rt > 0 else None))
    B = Agent(playouts=pb, seed=seed * 13 + 2, mode='hidden', name='B',
              net=netB, nn_blend=blend, value_alpha=valpha, batch=64, topk=48,
              resign_threshold=(rt if rt > 0 else None))
    black, white = (A, B) if a_black else (B, A)
    try:
        res, gs = play_one(black, white, seed, mode='hidden', komi=6.5)
    except Exception as ex:
        print('seed %d FAILED %r' % (seed, ex), flush=True)
        continue
    w = res['winner']
    who = 'draw' if w == 0 else ('A' if (w == BLACK) == a_black else 'B')
    rec = dict(seed=seed, a_black=a_black, winner=who,
               black=res.get('black'), white=res.get('white'),
               moves=gs.move_number,
               knives=[[c, s] for c, s in gs.knife_log],
               sec=round(time.perf_counter() - t, 1))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rec, f)
    print('  g%-4d A=%-1s -> %-4s  B%s W%s  %d手 %.0fs'
          % (i, 'B' if a_black else 'W', who, rec['black'], rec['white'],
             rec['moves'], rec['sec']), flush=True)
'''


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def binom_p(k, n):
    """双侧二项检验 p 值（H0: p=0.5），小 n 精确求和。"""
    if n == 0:
        return 1.0
    def pmf(i):
        return math.comb(n, i) * 0.5 ** n
    obs = pmf(k)
    tail = sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-12)
    return min(1.0, tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--playouts', type=int, default=200)
    ap.add_argument('--playouts-b', type=int, default=None)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--blend', type=float, default=0.3)
    ap.add_argument('--value-alpha', type=float, default=1.0)
    ap.add_argument('--resign', type=float, default=0.0,
                    help='认输阈值（目），0 关闭。默认关闭：历史对局曾拖到 '
                         '300+ 手，打开后平均手数降一半以上')
    ap.add_argument('--tag', default='duel')
    a = ap.parse_args()
    pb = a.playouts_b or a.playouts

    outdir = os.path.join('data', 'duel_' + a.tag)
    os.makedirs(outdir, exist_ok=True)
    script = os.path.join('data', '_duel_child.py')
    with open(script, 'w', encoding='utf-8') as f:
        f.write(CHILD)
    per = (a.games + a.procs - 1) // a.procs
    procs = []
    for w in range(a.procs):
        seed0 = 70000 + w * per
        log = open(os.path.join(outdir, 'w%d.log' % w), 'w',
                   encoding='utf-8')
        p = subprocess.Popen(
            [sys.executable, script, str(seed0), str(per), str(a.playouts),
             str(pb), a.a, a.b, outdir, str(a.blend), str(a.value_alpha),
             str(a.resign)],
            stdout=log, stderr=subprocess.STDOUT)
        procs.append((p, log))
    t0 = time.perf_counter()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(10)
        n = len(glob.glob(os.path.join(outdir, 'g*.json')))
        print('  %d/%d 局  %.0fs' % (n, a.games, time.perf_counter() - t0),
              flush=True)
    for _, log in procs:
        log.close()

    recs = []
    for f in sorted(glob.glob(os.path.join(outdir, 'g*.json'))):
        try:
            recs.append(json.load(open(f, encoding='utf-8')))
        except Exception:
            pass
    wa = sum(1 for r in recs if r['winner'] == 'A')
    wb = sum(1 for r in recs if r['winner'] == 'B')
    dr = sum(1 for r in recs if r['winner'] == 'draw')
    n = wa + wb
    lo, hi = wilson(wa, n)
    p = binom_p(wa, n)
    moves = [r['moves'] for r in recs]
    knives = [len(r['knives']) for r in recs]
    print('\n=== %s ===' % a.tag)
    print('A=%s  B=%s  playouts %d/%d  n=%d'
          % (os.path.basename(a.a), os.path.basename(a.b), a.playouts, pb, n))
    print('A %d : %d B  (draw %d)  A 胜率 %.1f%%  Wilson95 [%.1f%%, %.1f%%]'
          '  二项 p=%.4f  %s'
          % (wa, wb, dr, 100.0 * wa / max(1, n), 100 * lo, 100 * hi, p,
             '显著' if p < 0.05 else '不显著'))
    print('平均手数 %.1f | 平均飞刀 %.2f 把 | %.0fs'
          % (sum(moves) / max(1, len(moves)), sum(knives) / max(1, len(knives)),
             time.perf_counter() - t0))
    json.dump({'a': a.a, 'b': a.b, 'win_a': wa, 'win_b': wb, 'draw': dr,
               'playouts': a.playouts, 'playouts_b': pb,
               'wilson': [lo, hi], 'p': p, 'sec': time.perf_counter() - t0,
               'recs': recs},
              open(os.path.join('data', 'duel_%s.json' % a.tag), 'w',
                   encoding='utf-8'))


if __name__ == '__main__':
    main()
