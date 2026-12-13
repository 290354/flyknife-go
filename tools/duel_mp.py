"""多进程配对对局：一次跑上百局，用统计显著性判定强弱。

单进程跑 9 路 400 playouts 约 30 秒/局，10 局就要 5 分钟，样本量永远不够
（10 局的胜率标准误是 ±16%，什么差异都测不出来）。这里把每局丢进独立
进程，12 核机器能拿到 10 倍吞吐。

用法：
    python tools/duel_mp.py --games 100 --pa 400 --pb 100
    python tools/duel_mp.py --games 100 --pa 300 --pb 300 --b-no-knife
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from flyknife.engine import Match                       # noqa: E402
from flyknife.policy import Policy                      # noqa: E402

SPEC = {}


def _init(spec):
    """Windows 用 spawn 启动子进程，模块级 SPEC 不会自动继承，
    必须通过 initializer 显式灌进去。"""
    SPEC.update(spec)


def play(job):
    """job = (game_index, seed, a_is_black)"""
    gi, seed, a_black = job
    sa, sb = SPEC['a'], SPEC['b']
    pol_a = Policy(sa.get('pol_seed', 1))
    pol_b = Policy(sb.get('pol_seed', 2))
    if sa.get('policy_path') and os.path.exists(sa['policy_path']):
        pol_a.load(sa['policy_path'])
    if sb.get('policy_path') and os.path.exists(sb['policy_path']):
        pol_b.load(sb['policy_path'])
    from flyknife.engine import Agent
    A = Agent(playouts=sa['playouts'], seed=sa['seed'], mode=sa['mode'],
              knife_aware=sa['knife_aware'], robust=sa['robust'],
              policy=pol_a, name='A',
              knife_w=sa.get('knife_w'), knife_hot=sa.get('knife_hot'))
    B = Agent(playouts=sb['playouts'], seed=sb['seed'], mode=sb['mode'],
              knife_aware=sb['knife_aware'], robust=sb['robust'],
              policy=pol_b, name='B',
              knife_w=sb.get('knife_w'), knife_hot=sb.get('knife_hot'))
    black, white = (A, B) if a_black else (B, A)
    m = Match(black, white, komi=6.5, mode=sa['mode'], seed=seed,
              max_moves=400, verbose=False)
    gs = m.run()
    r = gs.result or {'black': 0, 'white': 0, 'winner': 0}
    # 以 A 的视角算目差（黑减白，A 执白时取反）
    d = (r['black'] - r['white']) * (1 if a_black else -1)
    w = r['winner']
    if w == 0:
        who = 0
    else:
        a_won = (w == 1) == a_black
        who = 1 if a_won else -1
    return {'game': gi, 'seed': seed, 'a_black': a_black, 'winner': who,
            'diff': d, 'moves': gs.move_number,
            'knives': len(gs.knife_log)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--pa', type=int, default=400)
    ap.add_argument('--pb', type=int, default=100)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--seed0', type=int, default=5000)
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--b-no-knife', action='store_true')
    ap.add_argument('--b-no-robust', action='store_true')
    ap.add_argument('--a-policy', default='')
    ap.add_argument('--b-policy', default='')
    ap.add_argument('--a-knife-w', type=float, default=None,
                    help='A 的飞刀估值（默认用 eval.W.knife）')
    ap.add_argument('--b-knife-w', type=float, default=None)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    SPEC['a'] = dict(playouts=a.pa, seed=1, mode=a.mode, knife_aware=True,
                     robust=1.0, pol_seed=1, policy_path=a.a_policy,
                     knife_w=a.a_knife_w,
                     knife_hot=None if a.a_knife_w is None
                     else a.a_knife_w * 0.67)
    SPEC['b'] = dict(playouts=a.pb, seed=2, mode=a.mode,
                     knife_aware=not a.b_no_knife,
                     robust=0.0 if a.b_no_robust else 1.0,
                     pol_seed=2, policy_path=a.b_policy,
                     knife_w=a.b_knife_w,
                     knife_hot=None if a.b_knife_w is None
                     else a.b_knife_w * 0.67)

    jobs = [(g, a.seed0 + g, g % 2 == 0) for g in range(a.games)]
    with Pool(a.procs, initializer=_init, initargs=(SPEC,)) as pool:
        rows = pool.map(play, jobs, chunksize=1)

    ds = [r['diff'] for r in rows]
    n = len(ds)
    m = sum(ds) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in ds) / max(1, n - 1))
    se = sd / math.sqrt(n)
    wins = sum(1 for r in rows if r['winner'] == 1)
    losses = sum(1 for r in rows if r['winner'] == -1)
    draws = n - wins - losses
    t = m / se if se > 0 else 0.0

    if not a.quiet:
        for r in rows:
            print('  game %3d seed=%d A=%s -> %s  d=%+7.1f  %d手'
                  % (r['game'], r['seed'], 'B' if r['a_black'] else 'W',
                     'A' if r['winner'] == 1 else ('B' if r['winner'] == -1
                                                   else '='),
                     r['diff'], r['moves']))
    print('=' * 62)
    print('A(%d p) vs B(%d p)  n=%d' % (a.pa, a.pb, n))
    print('  平均目差 %+.2f  (sd %.1f, se %.2f, t=%.2f)' % (m, sd, se, t))
    print('  A胜 %d : B胜 %d (和 %d)   胜率 %.1f%%' %
          (wins, losses, draws, 100.0 * (wins + 0.5 * draws) / n))
    if abs(t) >= 2.0:
        print('  -> 差异显著 (|t| >= 2)')
    else:
        print('  -> 不显著 (|t| < 2)，样本不足或差异不存在')
    return 0


if __name__ == '__main__':
    sys.exit(main())
