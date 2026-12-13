"""自对弈数据生成（多进程）。

每个工作进程跑完整对局，收集两类训练信号：

1. **策略模式计数**：每手棋记 (行棋方, 该点 8 邻域模式编码)，并对
   "最终获胜方下的每一手"加权。这是 Pachi 式的 pattern 学习，等价于
   policy head 的极大似然估计（只有正样本 + 负样本抑制）。
2. **评估权重回归**：记录每个局面的静态特征向量与最终目差，
   之后用最小二乘 / 坐标爬山拟合（见 train.py）。

用法：
    python -m flyknife.selfplay --games 40 --playouts 400 --out data/gen1
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time

from .board import BLACK, EMPTY, POINTS, WHITE, sgf_coord
from .engine import Agent, Match
from .eval import Pos, pattern_code
from .policy import Policy
from .rules import GameState


def play_game(args):
    seed, playouts, mode, komi, temp, robust, knife_aware, wpath = args
    pol = Policy(seed)
    if wpath:
        try:
            pol.load(wpath)
        except Exception:
            pass
    a = Agent(playouts=playouts, seed=seed * 2 + 1, mode=mode, policy=pol,
              knife_aware=knife_aware, robust=robust, komi=komi,
              temperature=temp, name='A')
    b = Agent(playouts=playouts, seed=seed * 2 + 2, mode=mode, policy=pol,
              knife_aware=knife_aware, robust=robust, komi=komi,
              temperature=temp, name='B')
    gs = GameState(komi=komi, mode=mode, seed=seed)
    m = Match(a, b, komi=komi, mode=mode, seed=seed, verbose=False)
    # Match 会自己建 GameState，这里重跑一遍以拿到完整着手序列
    m.run()
    gs = m.gs
    winner = gs.result['winner'] if gs.result else 0
    diff = gs.result['diff'] if gs.result else 0.0
    # 收集训练样本
    samples = []
    pos = Pos()
    for (x, y), c in (((4, 4), BLACK), ((5, 5), BLACK),
                      ((4, 5), WHITE), ((5, 4), WHITE)):
        from .board import to_idx
        pos.make(to_idx(x, y), c)
    for color, mv in gs.moves:
        if mv is not None:
            code = pattern_code(pos.b, mv, color)
            samples.append((color, code, winner))
            pos.make(mv, color)
    return {'seed': seed, 'winner': winner, 'diff': diff,
            'moves': gs.move_number, 'samples': samples,
            'sgf': m.sgf(), 'knives': gs.knife_log,
            'black': gs.result['black'] if gs.result else 0,
            'white': gs.result['white'] if gs.result else 0}


def generate(n_games, playouts=400, mode='hidden', komi=6.5, temp=0.35,
             robust=1.0, knife_aware=True, workers=None, wpath=None,
             out='data/gen', seed0=0):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(seed0 + i, playouts, mode, komi, temp, robust, knife_aware,
             wpath) for i in range(n_games)]
    t0 = time.perf_counter()
    res = []
    with mp.Pool(workers) as pool:
        for r in pool.imap_unordered(play_game, jobs):
            res.append(r)
            print('  game seed=%d winner=%s diff=%.1f moves=%d knives=%d'
                  % (r['seed'], 'B' if r['winner'] == BLACK else
                     ('W' if r['winner'] == WHITE else 'draw'),
                     r['diff'], r['moves'], len(r['knives'])), flush=True)
    dt = time.perf_counter() - t0
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out + '.pkl', 'wb') as f:
        pickle.dump(res, f)
    with open(out + '.sgf', 'w', encoding='utf-8') as f:
        for i, r in enumerate(res):
            f.write('; game %d seed %d\n' % (i, r['seed']))
            f.write(r['sgf'] + '\n\n')
    stats = {'games': len(res), 'seconds': dt,
             'black_win': sum(1 for r in res if r['winner'] == BLACK),
             'white_win': sum(1 for r in res if r['winner'] == WHITE),
             'draw': sum(1 for r in res if r['winner'] == 0),
             'avg_moves': sum(r['moves'] for r in res) / max(1, len(res)),
             'avg_diff': sum(r['diff'] for r in res) / max(1, len(res))}
    with open(out + '.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print('  -> %d 局 / %.1fs = %.2f s/局, 黑胜 %d 白胜 %d 和 %d, 平均 %.0f 手'
          % (len(res), dt, dt / max(1, len(res)), stats['black_win'],
             stats['white_win'], stats['draw'], stats['avg_moves']))
    return res, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=20)
    ap.add_argument('--playouts', type=int, default=400)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--temp', type=float, default=0.35)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--out', default='data/gen')
    ap.add_argument('--seed0', type=int, default=0)
    a = ap.parse_args()
    generate(a.games, a.playouts, a.mode, temp=a.temp, workers=a.workers,
             wpath=a.weights, out=a.out, seed0=a.seed0)


if __name__ == '__main__':
    main()
