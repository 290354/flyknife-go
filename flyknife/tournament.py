"""评测：跑对局、统计胜率、生成报告。

用法：
    python -m flyknife.tournament --games 10 --playouts 400
    python -m flyknife.tournament --ablate
"""
import argparse
import json
import os
import sys
import time

from .board import BLACK, WHITE
from .engine import Agent, Match
from .policy import Policy
from .rules import GameState


def play_one(black, white, seed, mode='hidden', komi=6.5, verbose=False):
    m = Match(black, white, komi=komi, mode=mode, seed=seed, verbose=verbose)
    gs = m.run()
    res = gs.result or {'winner': 0, 'diff': 0.0}
    return res, gs


def duel(agent_a, agent_b, games=6, mode='hidden', komi=6.5, seed0=1000,
         swap=True, verbose=False, label='A vs B'):
    """A 与 B 交替执黑，返回 (a胜, b胜, 和, 明细)。"""
    win_a = win_b = draw = 0
    rows = []
    t0 = time.perf_counter()
    for g in range(games):
        seed = seed0 + g
        a_is_black = (g % 2 == 0) if swap else True
        black = agent_a if a_is_black else agent_b
        white = agent_b if a_is_black else agent_a
        res, gs = play_one(black, white, seed, mode=mode, komi=komi,
                           verbose=verbose)
        w = res['winner']
        if w == 0:
            draw += 1
            who = 'draw'
        elif (w == BLACK) == a_is_black:
            win_a += 1
            who = 'A'
        else:
            win_b += 1
            who = 'B'
        rows.append({'game': g, 'seed': seed, 'a_black': a_is_black,
                     'winner': who, 'black': res['black'],
                     'white': res['white'], 'diff': res['diff'],
                     'moves': gs.move_number,
                     'knives': gs.knife_log})
        print('  %s game %d seed=%d A=%s -> %s  B%.1f W%.1f (%.1f)  %d手'
              % (label, g, seed, 'B' if a_is_black else 'W', who,
                 res['black'], res['white'], res['diff'], gs.move_number))
    dt = time.perf_counter() - t0
    print('  %s 合计: A %d : B %d (和 %d), %.1fs'
          % (label, win_a, win_b, draw, dt))
    return win_a, win_b, draw, rows


def ablate(playouts=300, games=6, seed0=2000):
    """消融：逐项关掉创新机制，看胜率掉多少。"""
    pol = Policy(1)
    full = Agent(playouts=playouts, seed=1, policy=pol, mode='hidden',
                 knife_aware=True, name='full')
    out = {}

    variants = [
        ('no-knife-layer', dict(knife_aware=False)),
        ('no-robust', dict(knife_aware=True, robust=0.0)),
        ('mode-open', dict(knife_aware=True, mode='open')),
    ]
    for name, kw in variants:
        base_kw = dict(playouts=playouts, seed=2, policy=Policy(2),
                       mode='hidden', knife_aware=True)
        base_kw.update(kw)
        v = Agent(name=name, **base_kw)
        wa, wb, dr, _ = duel(full, v, games=games, seed0=seed0,
                             label='full vs %s' % name)
        out[name] = {'win': wa, 'loss': wb, 'draw': dr}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=6)
    ap.add_argument('--playouts', type=int, default=400)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--ablate', action='store_true')
    ap.add_argument('--json', default='')
    a = ap.parse_args()

    if a.ablate:
        res = ablate(playouts=a.playouts, games=a.games)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if a.json:
            with open(a.json, 'w', encoding='utf-8') as f:
                json.dump(res, f, indent=2, ensure_ascii=False)
        return

    strong = Agent(playouts=a.playouts, seed=1, mode=a.mode, name='strong')
    weak = Agent(playouts=max(40, a.playouts // 5), seed=2, mode=a.mode,
                 name='weak')
    duel(strong, weak, games=a.games, mode=a.mode, label='strong vs weak')


if __name__ == '__main__':
    main()
