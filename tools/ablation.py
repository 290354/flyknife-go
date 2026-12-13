"""整局配对实验：飞刀层到底值多少目？

胜率在 9 路盘上噪声极大（每局目差标准差约 10 目，20 局的胜率标准误约 ±11%），
所以这里直接测「整局平均目差」，并且黑白各半、同种子配对。

用法：python tools/ablation.py [--games 40] [--playouts 200]
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flyknife.board import BLACK, WHITE
from flyknife.engine import Agent
from flyknife.policy import Policy
from flyknife.rules import GameState
from flyknife.eval import W


def play_one(agent_b, agent_w, mode, seed, komi=6.5, max_moves=400):
    gs = GameState(komi=komi, mode=mode, seed=seed, max_stones=max_moves)
    stuck = 0
    while gs.result is None:
        ag = agent_b if gs.to_move == BLACK else agent_w
        seq = ag.think(gs, verbose=False)
        if not seq:
            seq = [None]
        moved = False
        for mv in seq:
            if gs.result is not None:
                break
            try:
                gs.play(mv)
                moved = True
            except Exception:
                # 非法手：直接弃手，避免同一局面反复重算导致死循环
                try:
                    gs.play(None)
                    moved = True
                except Exception:
                    pass
                break
        # 死活不出手（或局面卡住）就强制弃手推进
        if not moved:
            try:
                gs.play(None)
            except Exception:
                pass
            stuck += 1
            if stuck > 8:
                break
        else:
            stuck = 0
        if gs.move_number >= max_moves:
            break
    if gs.result is None:
        bb, ww = gs.score(komi)
        return bb - ww - komi
    r = gs.result
    if isinstance(r, dict):
        return r['black'] - r['white']
    return r[0] - r[1] - komi


def run(label, mk_a, mk_b, games, mode, seed0, playouts):
    diffs = []      # 以 A 的视角的目差（正 = A 好）
    for i in range(games):
        seed = seed0 + i
        a_black = (i % 2 == 0)
        A = mk_a(seed, playouts)
        B = mk_b(seed, playouts)
        if a_black:
            d = play_one(A, B, mode, seed)
        else:
            d = -play_one(B, A, mode, seed)
        diffs.append(d)
        print('  %-22s game %2d  A=%s  d=%+6.1f' %
              (label, i, 'B' if a_black else 'W', d), flush=True)
    n = len(diffs)
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / (n ** 0.5) if n else 0.0
    wins = sum(1 for d in diffs if d > 0)
    print('=' * 62)
    print('%s : n=%d  平均目差 %+.2f  (sd %.1f, se %.2f)  A胜 %d/%d'
          % (label, n, m, sd, se, wins, n))
    return m, se, wins, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--playouts', type=int, default=200)
    ap.add_argument('--knife', type=float, default=None)
    a = ap.parse_args()

    if a.knife is not None:
        W.knife = a.knife
        W.knife_hot = a.knife * 0.67

    def mk(aware, tag):
        def f(seed, playouts):
            return Agent(playouts=playouts, seed=seed, mode='hidden',
                         knife_aware=aware, policy=Policy(seed % 7 + 1),
                         name=tag)
        return f

    print('### 实验 1：飞刀期望层 + 稳健性  (aware)  vs  关掉 (no-knife)')
    run('aware vs no-knife', mk(True, 'aware'), mk(False, 'no-knife'),
        a.games, 'hidden', 9000, a.playouts)

    print()
    print('### 实验 2：稳健性修正单独消融  (aware vs aware-robust0)')
    def mk_norob(seed, playouts):
        return Agent(playouts=playouts, seed=seed, mode='hidden',
                     knife_aware=True, robust=0.0,
                     policy=Policy(seed % 7 + 1), name='no-robust')
    run('aware vs no-robust', mk(True, 'aware'), mk_norob,
        a.games, 'hidden', 9500, a.playouts)

    print()
    print('### 实验 3：训练后的策略表 vs 随机先验  (trained vs untrained)')
    import os
    pp = os.path.join(os.path.dirname(__file__), '..', 'data', 'policy.json')
    def mk_trained(seed, playouts):
        pol = Policy(seed % 7 + 1)
        if os.path.exists(pp):
            pol.load(pp)
        return Agent(playouts=playouts, seed=seed, mode='hidden',
                     knife_aware=True, policy=pol, name='trained')
    run('trained vs untrained', mk_trained, mk(True, 'untrained'),
        a.games, 'hidden', 9700, a.playouts)
    return 0


if __name__ == '__main__':
    sys.exit(main())
