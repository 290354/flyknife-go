"""命令行入口：人机对弈 / 机机对局 / 复盘。

    python -m flyknife.cli play --playouts 800            # 人执黑 vs AI
    python -m flyknife.cli play --color W --level 3       # 人执白，AI 3 档
    python -m flyknife.cli selfplay --games 4             # 看 AI 自己打
    python -m flyknife.cli bench --playouts 400           # 跑分 + 消融

坐标输入：D4 / d4 / 4,4（0 基）/ pass / resign / board / undo
"""
import argparse
import sys
import time

from .board import BLACK, EMPTY, WHITE, POINTS, XY, sgf_coord, to_ascii, to_idx
from .engine import Agent, Match
from .policy import Policy
from .rules import GameState, IllegalMove

LEVELS = {
    1: dict(playouts=60, name='入门'),
    2: dict(playouts=200, name='业余低段'),
    3: dict(playouts=600, name='业余高段'),
    4: dict(playouts=1600, name='强业余'),
    5: dict(playouts=4000, name='接近职业(9路)'),
}


def parse_move(s, gs):
    """把用户输入解析成 idx；返回 ('move', idx) / ('pass',None) / ('undo',None)。"""
    t = s.strip().lower()
    if t in ('pass', 'p', '停一手', '弃手'):
        return ('pass', None)
    if t in ('resign', 'r', '认输'):
        return ('resign', None)
    if t in ('undo', 'u', '悔棋'):
        return ('undo', None)
    if t in ('board', 'b', '棋盘'):
        return ('board', None)
    if ',' in t:
        try:
            x, y = [int(v) for v in t.split(',')]
            return ('move', to_idx(x, y))
        except Exception:
            return ('bad', None)
    letters = 'abcdefghj'
    if len(t) >= 2 and t[0] in letters:
        x = letters.index(t[0])
        try:
            y = int(t[1:]) - 1
        except Exception:
            return ('bad', None)
        if 0 <= y < 9:
            return ('move', to_idx(x, y))
    return ('bad', None)


def _load_net(path, device='cuda'):
    """加载网络权重；失败时返回 None 并打印原因（人机对弈不能因权重崩掉）。

    GPU 不可用就退回 CPU：9 路 b10c128 在 CPU 上约 21ms/次前向，
    配 batch=64 还能跑到 ~100 pps，人机对弈够用。
    """
    if not path:
        return None
    try:
        import os
        if not os.path.exists(path):
            print('警告：找不到权重 %s，退回手写评估' % path)
            return None
        from .nn import Net
        dev = device
        try:
            import torch
            if dev == 'cuda' and not torch.cuda.is_available():
                dev = 'cpu'
                print('警告：CUDA 不可用，网络跑在 CPU 上')
        except Exception:
            dev = 'cpu'
        net = Net.load(path, device=dev)
        print('已加载网络：%s（%s）' % (path, dev))
        return net
    except Exception as e:
        print('警告：加载权重失败（%r），退回手写评估' % (e,))
        return None


def cmd_play(a):
    lv = LEVELS.get(a.level, LEVELS[3])
    playouts = a.playouts or lv['playouts']
    human = BLACK if a.color.upper() == 'B' else WHITE
    net = _load_net(a.net, a.device)
    ai = Agent(playouts=playouts, mode=a.mode, seed=a.seed,
               temperature=a.temp, net=net,
               nn_blend=(a.nn_blend if net else 0.0),
               value_alpha=a.value_alpha, batch=64, topk=48,
               name='AI(%s)' % lv['name'])
    gs = GameState(komi=a.komi, mode=a.mode, seed=a.seed)

    print('九路飞刀 | 你执%s | AI %s (%d playouts) | 贴目 %.1f'
          % ('黑' if human == BLACK else '白', lv['name'], playouts, a.komi))
    print('输入：D4 / pass / resign / undo / board')
    print(gs.to_ascii())
    undo_stack = []

    while gs.result is None:
        if gs.to_move == human:
            try:
                raw = input('\n你的着手 > ')
            except (EOFError, KeyboardInterrupt):
                print('\n退出。')
                return
            kind, idx = parse_move(raw, gs)
            if kind == 'bad':
                print('  无法识别，试试 D4 或 4,4')
                continue
            if kind == 'board':
                print(gs.to_ascii())
                continue
            if kind == 'resign':
                print('你认输了。AI 胜。')
                return
            if kind == 'undo':
                if len(undo_stack) >= 2:
                    for _ in range(2):
                        rec = undo_stack.pop()
                        gs.unmake_move(rec) if hasattr(gs, 'unmake_move') else None
                    print(gs.to_ascii())
                else:
                    print('  没有可悔的棋。')
                continue
            seq = [idx]
        else:
            print('\nAI 思考中...')
            seq = ai.think(gs, verbose=a.verbose)
            i = ai.last_info
            print('  %d playouts / %.2fs = %.0f pps | 飞刀概率 %.0f%%'
                  % (i['playouts'], i['time'], i['pps'], 100 * i['knife_p']))
            if i['dist']:
                parts = []
                for mv, p, q, n in i['dist'][:5]:
                    parts.append('%s %.0f%%' % ('pass' if mv < 0
                                                else sgf_coord(mv), 100 * p))
                print('  候选: ' + '  '.join(parts))

        for mv in seq:
            if gs.result is not None:
                break
            if mv is not None and gs.board.b[mv] != EMPTY:
                mv = None
            try:
                gs.play(mv)
            except IllegalMove as e:
                print('  非法着手: %s' % e)
                gs.play(None)
        print()
        print(gs.to_ascii())

    r = gs.result
    w = r['winner']
    who = '黑' if w == BLACK else ('白' if w == WHITE else '和棋')
    print('\n终局：%s 胜 %.1f 目 (黑 %.1f / 白 %.1f, 贴目 %.1f, 死子 %d)'
          % (who, r['diff'], r['black'], r['white'], r['komi'], r['dead']))
    print('结果：%s' % ('你赢了！' if w == human else 'AI 胜。'))
    if a.sgf:
        with open(a.sgf, 'w', encoding='utf-8') as f:
            f.write(Match(ai, ai, komi=a.komi, mode=a.mode).sgf_of(gs)
                    if hasattr(Match, 'sgf_of') else '')
        print('SGF 已保存: %s' % a.sgf)


def cmd_selfplay(a):
    lv = LEVELS.get(a.level, LEVELS[3])
    playouts = a.playouts or lv['playouts']
    net = _load_net(a.net, a.device)
    pol = Policy(a.seed)
    if a.weights:
        pol.load(a.weights)
        print('已加载权重: %s' % a.weights)
    kw = dict(mode=a.mode, temperature=a.temp, net=net,
              nn_blend=(a.nn_blend if net else 0.0),
              value_alpha=a.value_alpha, batch=64, topk=48)
    if net is None:
        kw['policy'] = pol
    x = Agent(playouts=playouts, seed=a.seed, name='黑方', **kw)
    o = Agent(playouts=playouts, seed=a.seed + 1, name='白方', **kw)
    for g in range(a.games):
        print('\n' + '=' * 50 + '\n第 %d 局\n' % (g + 1))
        m = Match(x, o, komi=a.komi, mode=a.mode, seed=a.seed + g,
                  verbose=a.verbose)
        gs = m.run()
        r = gs.result or {}
        print('结果: 黑 %.1f / 白 %.1f 差 %.1f, %d 手, 飞刀 %s'
              % (r.get('black', 0), r.get('white', 0), r.get('diff', 0),
                 gs.move_number, gs.knife_log))


def cmd_bench(a):
    from .tournament import duel
    lv = LEVELS.get(a.level, LEVELS[3])
    playouts = a.playouts or lv['playouts']
    print('基准测试：%d 局 @ %d playouts, 模式 %s' % (a.games, playouts, a.mode))
    net = _load_net(a.net, a.device)
    kw = dict(mode=a.mode, net=net,
              nn_blend=(a.nn_blend if net else 0.0),
              value_alpha=a.value_alpha, batch=64, topk=48)
    strong = Agent(playouts=playouts, seed=1, name='strong', **kw)
    weak = Agent(playouts=max(30, playouts // 4), seed=2, name='weak', **kw)
    duel(strong, weak, games=a.games, mode=a.mode,
         label='strong(=%d) vs weak(=%d)' % (playouts, playouts // 4))


def main(argv=None):
    ap = argparse.ArgumentParser(prog='flyknife')
    sub = ap.add_subparsers(dest='cmd')

    p = sub.add_parser('play', help='人机对弈')
    p.add_argument('--color', default='B')
    p.add_argument('--level', type=int, default=3)
    p.add_argument('--playouts', type=int, default=0)
    p.add_argument('--mode', default='hidden')
    p.add_argument('--komi', type=float, default=6.5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--temp', type=float, default=0.0)
    p.add_argument('--net', default='', help='网络权重 .pt（不填则纯手写评估）')
    p.add_argument('--device', default='cuda')
    p.add_argument('--nn-blend', type=float, default=0.3)
    p.add_argument('--value-alpha', type=float, default=1.0)
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--sgf', default='')
    p.set_defaults(func=cmd_play)

    p = sub.add_parser('selfplay', help='AI 自对弈')
    p.add_argument('--games', type=int, default=2)
    p.add_argument('--level', type=int, default=3)
    p.add_argument('--playouts', type=int, default=0)
    p.add_argument('--mode', default='hidden')
    p.add_argument('--komi', type=float, default=6.5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--temp', type=float, default=0.15)
    p.add_argument('--weights', default='')
    p.add_argument('--net', default='', help='网络权重 .pt')
    p.add_argument('--device', default='cuda')
    p.add_argument('--nn-blend', type=float, default=0.3)
    p.add_argument('--value-alpha', type=float, default=1.0)
    p.add_argument('--verbose', action='store_true')
    p.set_defaults(func=cmd_selfplay)

    p = sub.add_parser('bench', help='跑分/消融')
    p.add_argument('--games', type=int, default=6)
    p.add_argument('--level', type=int, default=3)
    p.add_argument('--playouts', type=int, default=0)
    p.add_argument('--mode', default='hidden')
    p.add_argument('--net', default='')
    p.add_argument('--device', default='cuda')
    p.add_argument('--nn-blend', type=float, default=0.3)
    p.add_argument('--value-alpha', type=float, default=1.0)
    p.set_defaults(func=cmd_bench)

    a = ap.parse_args(argv)
    if not getattr(a, 'func', None):
        ap.print_help()
        return 1
    a.func(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
