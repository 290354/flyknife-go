"""训练闭环：自对弈 -> 策略模式表更新 -> 评测验证 -> 权重落盘。

设计取舍（与 KataGo 的对应关系）
--------------------------------
KataGo 用神经网络 policy/value 头，训练靠「搜索结果蒸馏」：把 MCTS 的
访问分布当软标签去拟合策略网。本项目零依赖、纯 Python，无法跑卷积网络，
于是把同一条蒸馏原则压到「3x3 模式表」这个极小假设空间上：

    policy head  ≈  Policy.w[color][pattern_code]   （6561 个 3 进制模式）
    value head   ≈  eval.evaluate() 的标定系数     （见 data/calib.json）

训练信号用 **访问计数** 而不是着法本身 —— 这正是 KataGo 的关键改进：
一手棋被搜索访问 200 次说明它是好棋，即使最终没被选中；
只学着法会把搜索的探索噪声一起学进去。

用法：
    python -m flyknife.train --gen 4 --games 24 --playouts 300
    python -m flyknife.train --gen 4 --games 24 --playouts 300 --eval-games 12
"""
import argparse
import json
import os
import time

from .board import BLACK, WHITE, POINTS, sgf_coord
from .engine import Agent, Match
from .policy import Policy
from .rules import GameState
from .tournament import duel

DATA = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'data')


# ----------------------------------------------------------------------
def collect_game(seed, playouts, mode, komi, temp, knife_aware, policy):
    """跑一局，收集 (color, pattern_code, weight) 训练样本。

    weight 用 MCTS 访问分布的平方根（软化长尾），并对胜方加权。
    """
    a = Agent(playouts=playouts, seed=seed * 2 + 1, mode=mode, policy=policy,
              knife_aware=knife_aware, komi=komi, temperature=temp, name='A')
    b = Agent(playouts=playouts, seed=seed * 2 + 2, mode=mode, policy=policy,
              knife_aware=knife_aware, komi=komi, temperature=temp, name='B')
    m = Match(a, b, komi=komi, mode=mode, seed=seed, verbose=False)

    samples = []

    def hook(gs, mv):
        if mv is None or not gs.moves:
            return
        color, _ = gs.moves[-1]
        agent = a if color == BLACK else b
        info = getattr(agent, 'last_info', None) or {}
        dist = info.get('dist') or []
        from .eval import pattern_code
        code = pattern_code(gs.board.b, mv, color)
        # 访问分布 -> 软标签（Q 值归一化到 0..1，再平方根软化长尾）
        w = 1.0
        for d in dist:
            if d[0] == mv:
                q = d[2] if len(d) > 2 else 0.0
                w = 0.35 + (abs(q) ** 0.5)
                break
        samples.append((color, code, w))

    m.on_move = hook
    m.run()
    gs = m.gs
    res = gs.result or {'winner': 0, 'diff': 0.0}
    return {'seed': seed, 'winner': res['winner'], 'diff': res['diff'],
            'moves': gs.move_number, 'samples': samples,
            'sgf': m.sgf(), 'knives': gs.knife_log,
            'black': res.get('black', 0), 'white': res.get('white', 0)}


# ----------------------------------------------------------------------
def train_round(policy, games=24, playouts=300, mode='hidden', komi=6.5,
                temp=0.3, knife_aware=True, seed0=0, alpha=80.0,
                win_weight=1.6, verbose=True):
    """一轮自对弈 + 策略表更新。返回本轮统计。"""
    t0 = time.perf_counter()
    results = []
    for g in range(games):
        r = collect_game(seed0 + g, playouts, mode, komi, temp,
                         knife_aware, policy)
        results.append(r)
        if verbose:
            print('  [train] game %2d seed=%d %s %.1f  %d手'
                  % (g, r['seed'],
                     {BLACK: 'B', WHITE: 'W'}.get(r['winner'], 'draw'),
                     r['diff'], r['moves']), flush=True)

    # 胜方加权：围棋没有"正确着法"，只有"赢棋的着法分布"
    for r in results:
        mult = win_weight if r['winner'] else 1.0
        for color, code, w in r['samples']:
            policy.train_count(color, code, w * mult)
    policy.flush_training(alpha=alpha)

    dt = time.perf_counter() - t0
    stats = {'games': len(results), 'seconds': dt,
             'black_win': sum(1 for r in results if r['winner'] == BLACK),
             'white_win': sum(1 for r in results if r['winner'] == WHITE),
             'draw': sum(1 for r in results if r['winner'] == 0),
             'avg_moves': sum(r['moves'] for r in results) / max(1, len(results)),
             'avg_diff': sum(r['diff'] for r in results) / max(1, len(results))}
    if verbose:
        print('  [train] %d 局 / %.1fs = %.2f s/局 | 黑 %d 白 %d 和 %d | '
              '平均 %.0f 手 %.1f 目'
              % (stats['games'], dt, dt / max(1, stats['games']),
                 stats['black_win'], stats['white_win'], stats['draw'],
                 stats['avg_moves'], stats['avg_diff']))
    return stats, results


# ----------------------------------------------------------------------
def evaluate(policy_new, policy_old, games=12, playouts=300, mode='hidden',
             komi=6.5, seed0=9000, label='candidate vs base'):
    """新旧策略表对打（同一搜索配置），返回胜率。

    这是 KataGo 的 gating 环节：新权重必须打赢旧权重才被接受，
    否则训练只是在自我强化噪声。
    """
    a = Agent(playouts=playouts, seed=1, policy=policy_new, mode=mode,
              komi=komi, name='candidate')
    b = Agent(playouts=playouts, seed=2, policy=policy_old, mode=mode,
              komi=komi, name='base')
    wa, wb, dr, rows = duel(a, b, games=games, mode=mode, komi=komi,
                            seed0=seed0, label=label)
    total = max(1, wa + wb + dr)
    return {'win': wa, 'loss': wb, 'draw': dr,
            'winrate': (wa + 0.5 * dr) / total, 'rows': rows}


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', type=int, default=3, help='训练轮数')
    ap.add_argument('--games', type=int, default=16, help='每轮自对弈局数')
    ap.add_argument('--playouts', type=int, default=300)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--temp', type=float, default=0.3)
    ap.add_argument('--eval-games', type=int, default=8)
    ap.add_argument('--gate', type=float, default=0.55,
                    help='新权重接受门槛（胜率）')
    ap.add_argument('--out', default=os.path.join(DATA, 'policy.json'))
    ap.add_argument('--seed0', type=int, default=0)
    a = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    base = Policy(1)
    best_path = a.out
    history = []
    cur_winrate = 0.5

    for gen in range(a.gen):
        print('=' * 62)
        print('第 %d 轮：自对弈 %d 局 @ %d playouts (%s)'
              % (gen + 1, a.games, a.playouts, a.mode))
        cand = Policy(1000 + gen)
        cand.w = {BLACK: list(base.w[BLACK]), WHITE: list(base.w[WHITE])}

        stats, _ = train_round(cand, games=a.games, playouts=a.playouts,
                               mode=a.mode, temp=a.temp,
                               seed0=a.seed0 + gen * 1000)

        ev = evaluate(cand, base, games=a.eval_games, playouts=a.playouts,
                      mode=a.mode, seed0=9000 + gen * 100)
        accepted = ev['winrate'] >= a.gate
        print('  评测: 新 %.0f%% (胜%d 负%d 和%d) -> %s'
              % (100 * ev['winrate'], ev['win'], ev['loss'], ev['draw'],
                 '接受' if accepted else '拒绝'))
        if accepted:
            base = cand
            base.save(best_path)
            cur_winrate = ev['winrate']
            print('  已保存 -> %s' % best_path)
        history.append({'gen': gen + 1, 'train': stats,
                        'eval': {k: v for k, v in ev.items() if k != 'rows'},
                        'accepted': accepted})
        with open(os.path.join(DATA, 'train_log.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    print('=' * 62)
    print('训练完成，最佳权重: %s (接受时胜率 %.0f%%)'
          % (best_path, 100 * cur_winrate))


if __name__ == '__main__':
    main()
