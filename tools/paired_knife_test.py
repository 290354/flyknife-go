"""配对实验：飞刀回合里，"知道能连下两手"是否真的选出更好的两手？

做法（配对设计，抵消大部分噪声）：
  1. 用不同种子跑出多样的中盘局面（同一局面喂给两个选手）。
  2. 给当前行棋方强行安排一个飞刀回合。
  3. A(aware)：一次性规划两手（飞刀期望层，同方续走）。
     B(blind)：把这一手当普通一手思考，第二手再独立思考一次。
  4. 用同一个评估函数给两个结果打分，取差值。

用法：python tools/paired_knife_test.py [--cases 12] [--playouts 250]
"""
import argparse
import copy
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flyknife.board import BLACK, WHITE
from flyknife.engine import Agent
from flyknife.eval import evaluate
from flyknife.policy import Policy
from flyknife.rules import GameState


def build_midgame(seed, upto, playouts, pol):
    """用带温度的自对弈跑到中盘，返回 GameState。"""
    gs = GameState(komi=6.5, mode='hidden', seed=seed)
    ag = Agent(playouts=playouts, seed=seed, mode='hidden', knife_aware=True,
               policy=pol, temperature=1.0)
    guard = 0
    while gs.move_number < upto and gs.result is None and guard < 60:
        guard += 1
        seq = ag.think(gs, playouts=playouts, verbose=False)
        for mv in seq:
            if gs.result is not None:
                break
            try:
                gs.play(mv)
            except Exception:
                break
    return gs


def clone(gs):
    g = GameState(komi=gs.komi, mode='off', seed=0)
    g.board = gs.board.copy()
    g.search_pos = gs.search_pos.copy()
    g.search_hist = set(gs.search_hist)
    g.to_move = gs.to_move
    g.move_number = gs.move_number
    g.passes = gs.passes
    g.moves = list(gs.moves)
    g.knives_left = dict(gs.knives_left)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', type=int, default=12)
    ap.add_argument('--playouts', type=int, default=250)
    ap.add_argument('--upto', type=int, default=16)
    a = ap.parse_args()

    diffs = []
    seen = set()
    for s in range(a.cases * 3):
        if len(diffs) >= a.cases:
            break
        pol = Policy(100 + s)
        gs0 = build_midgame(2000 + s, a.upto, 120, pol)
        if gs0.result is not None or gs0.move_number < 8:
            continue
        key = (gs0.move_number, gs0.to_move,
               tuple(sorted((i, v) for i, v in enumerate(gs0.board.b) if v)))
        if key in seen:
            continue
        seen.add(key)

        col = gs0.to_move
        gA = clone(gs0)
        gB = clone(gs0)
        gA.cur_knife = True
        gA.knives_left = {BLACK: 1, WHITE: 1}

        aware = Agent(playouts=a.playouts, seed=700 + s, mode='off',
                      knife_aware=True, policy=Policy(100 + s))
        blind = Agent(playouts=a.playouts, seed=800 + s, mode='off',
                      knife_aware=False, policy=Policy(100 + s))

        seqA = aware.think(gA, playouts=a.playouts, verbose=False)
        for mv in seqA:
            try:
                gA.play(mv)
            except Exception:
                pass

        gB.cur_knife = False
        seqB = []
        m1 = blind.think(gB, playouts=a.playouts, verbose=False)[0]
        seqB.append(m1)
        try:
            gB.play(m1)
        except Exception:
            pass
        m2 = blind.think(gB, playouts=a.playouts, verbose=False)[0]
        seqB.append(m2)
        try:
            gB.play(m2)
        except Exception:
            pass

        kn = {BLACK: 0, WHITE: 0}
        vA = evaluate(gA.search_pos, col, 6.5, kn, False, 0.0)
        vB = evaluate(gB.search_pos, col, 6.5, kn, False, 0.0)
        diffs.append(vA - vB)
        print('case %-2d  aware=%-12s blind=%-12s  d=%+6.2f'
              % (len(diffs), seqA, seqB, vA - vB), flush=True)

    if not diffs:
        print('没有采到样本')
        return 1
    diffs.sort()
    n = len(diffs)
    wins = sum(1 for d in diffs if d > 0.01)
    loss = sum(1 for d in diffs if d < -0.01)
    print('-' * 60)
    print('n=%d  mean=%+.3f  median=%+.3f  胜/负/平 = %d/%d/%d'
          % (n, statistics.mean(diffs), statistics.median(diffs),
             wins, loss, n - wins - loss))
    return 0


if __name__ == '__main__':
    sys.exit(main())
