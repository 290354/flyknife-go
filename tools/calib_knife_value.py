"""标定"一把飞刀值多少目"。

方法：在窗口内的真实局面上，测「黑方白得一手」的估值增量。
这是飞刀价值的下界（真实飞刀还带信息优势与时机不可控性），
但足以判断 W.knife 的合理量级。

用法：python tools/calib_knife_value.py [--games 14] [--topk 10]
"""
import argparse
import random
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flyknife.board import BLACK, WHITE
from flyknife.eval import W, evaluate
from flyknife.policy import Policy
from flyknife.rules import GameState


class _View(object):
    """policy.candidates 需要 (pos, to_move, move_no) 的最小接口。"""
    __slots__ = ('pos', 'to_move', 'move_no')

    def __init__(self, pos, to_move, move_no=0):
        self.pos = pos
        self.to_move = to_move
        self.move_no = move_no


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=14)
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()

    pol = Policy(1)
    rng = random.Random(a.seed)
    vals = []
    for g in range(a.games):
        gs = GameState(komi=6.5, mode='off', seed=500 + g)
        while gs.result is None and gs.move_number < 40:
            view = _View(gs.search_pos, gs.to_move, gs.move_number)
            cands = pol.candidates(view, topk=12)
            if not cands:
                break
            ws = [p * p for p, _ in cands]
            tot = sum(ws)
            r = rng.random() * tot
            acc = 0.0
            mv = cands[-1][1]
            for (p, m), w in zip(cands, ws):
                acc += w
                if r <= acc:
                    mv = m
                    break
            try:
                gs.play(mv)
            except Exception:
                break
            if gs.move_number < 11 or gs.move_number % 3:
                continue
            st = gs.search_pos
            kn = {BLACK: 0, WHITE: 0}
            v0 = evaluate(st, BLACK, gs.komi, kn, False, 0.0)
            bestv = -1e9
            for p, m in pol.candidates(_View(st, BLACK, gs.move_number),
                                       topk=a.topk):
                rec = st.make(m, BLACK)
                if rec is None:
                    continue
                v = evaluate(st, BLACK, gs.komi, kn, False, 0.0)
                st.unmake(rec)
                if v > bestv:
                    bestv = v
            if bestv > -1e8:
                vals.append(bestv - v0)

    vals.sort()
    n = len(vals)
    if not n:
        print('没有采到样本')
        return 1
    q = lambda f: vals[min(n - 1, int(f * n))]
    print('样本 n=%d' % n)
    print('  自由补一手估值增量（目）:')
    print('    median = %+.2f' % statistics.median(vals))
    print('    mean   = %+.2f' % statistics.mean(vals))
    print('    p25    = %+.2f' % q(0.25))
    print('    p75    = %+.2f' % q(0.75))
    print('    p90    = %+.2f' % q(0.90))
    print('  当前 W.knife=%.2f  W.knife_hot=%.2f  W.tempo=%.2f'
          % (W.knife, W.knife_hot, W.tempo))
    return 0


if __name__ == '__main__':
    sys.exit(main())
