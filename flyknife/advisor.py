"""野狐实战助手：把「对手落子 + 飞刀状态」变成 AI 建议。

## 为什么不能只做一个棋盘

真实对局里，AI 缺的信息不是棋盘，而是**飞刀状态**：

  * 我还剩几把刀？（自己知道）
  * 对手还剩几把刀？（只知道他有没有用过，用过的次数从对局里数）
  * **对手这一手是不是飞刀回合的第二手？**（看对手是否连下了两手）
  * 我自己现在这一手是不是飞刀？（系统会提示我）

这些信息人工输入最可靠，所以本模块的核心是 `Situation`——一个显式的
飞刀状态描述，而不是从棋盘推断。

## 关键设计：两种「飞刀回合」必须区分

  1. **我拿到飞刀**：我要连下两手。AI 应该规划**两手**（第二手不能 pass），
     因为两手的价值耦合（第一手为第二手做准备）。
  2. **对手拿到飞刀**：对手连下两手。我只下**一手**，但要假设对手会补一刀，
     所以 AI 的评估要用「对手还有一手」的悲观视角。

`Situation.pending_second` 就是用来标记"本回合还欠一手"的。
"""
from .board import BLACK, EMPTY, WHITE, to_idx, XY
from .engine import Agent
from .rules import GameState, IllegalMove, knife_hazard


class Situation:
    """人工描述的对局状态（野狐界面的信息映射）。"""

    __slots__ = ('gs', 'my_color', 'knives_mine', 'knives_opp', 'note',
                 '_pre_opp')

    def __init__(self, my_color=BLACK, komi=6.5, knives_mine=2,
                 knives_opp=2, crosscut=True, mode='hidden', seed=None):
        self.my_color = my_color
        self.knives_mine = knives_mine
        self.knives_opp = knives_opp
        self.note = ''
        self._pre_opp = None      # 对手上一手之前的快照（用于补登飞刀）
        self.gs = GameState(komi=komi, mode=mode, seed=seed,
                            crosscut=crosscut)
        # 用人工输入的刀数覆盖随机发刀状态
        self._sync_knives()

    # ---------------- 刀数同步 ----------------
    def _sync_knives(self):
        """把人工输入的刀数**推入**引擎（只在初始化/手动修正时用）。"""
        opp = 3 - self.my_color
        self.gs.knives_left[self.my_color] = self.knives_mine
        self.gs.knives_left[opp] = self.knives_opp

    def _pull_knives(self):
        """把引擎真实刀数**拉回**人工字段。

        必须与 `_sync_knives` 成对使用：落子后引擎会扣刀，如果再用旧的
        人工值推回去，对手用过的刀就“复活”了（实测会把 1 把变回 2 把）。
        """
        opp = 3 - self.my_color
        self.knives_mine = self.gs.knives_left[self.my_color]
        self.knives_opp = self.gs.knives_left[opp]

    def set_knives(self, mine=None, opp=None):
        if mine is not None:
            self.knives_mine = int(mine)
        if opp is not None:
            self.knives_opp = int(opp)
        self._sync_knives()

    # ---------------- 落子 ----------------
    def opponent_move(self, coord, second=False):
        """记录对手一手。second=True 表示这是对手飞刀回合的第二手。

        难点：野狐界面上，用户可能第一手没意识到是飞刀，等对手连下
        第二手才发现。此时引擎已经把回合切给我方了，必须**回溯**：
        撤销对手那一手 → 把它标成飞刀第一手 → 重放 → 再下第二手。
        """
        idx = parse_coord(coord) if coord not in (None, '', 'pass') else None
        opp = 3 - self.my_color
        if second and self.gs.to_move != opp:
            # 回合已经切走了：说明第一手被当成普通一手。回溯重放。
            if self._pre_opp is None:
                raise ValueError('无法回溯：没有上一手的快照')
            first = self.gs.moves[-1][1] if self.gs.moves else None
            self.gs = self._pre_opp
            self._pre_opp = None
            # 不要在这里手动扣刀：重放第一手时 play() 会自己扣
            self.gs.cur_knife = True
            self.gs.play(first)          # 重放第一手，这次带飞刀标记
        elif second and not self.gs.pending_second:
            # 第一手在，但引擎不知道是飞刀 → 直接补标记
            self.knives_opp = max(0, self.knives_opp - 1)
            self._sync_knives()
            self.gs.pending_second = True
            self.gs.cur_knife = True
        if self.gs.to_move != opp:
            raise ValueError('现在不是对手的回合（当前 %s）'
                             % ('黑' if self.gs.to_move == BLACK else '白'))
        if not second:
            self._pre_opp = self.gs.clone()
        self.gs.play(idx)
        self._pull_knives()
        return self.gs

    def opponent_knife_turn(self, first, second):
        """对手用飞刀连下两手（一次录完）。"""
        self.opponent_move(first, second=False)
        self.opponent_move(second, second=True)
        return self.gs

    def my_move_played(self, coord):
        """记录我自己已经下出的一手（用户在野狐下完后回报）。"""
        idx = parse_coord(coord) if coord not in (None, '', 'pass') else None
        if self.gs.to_move != self.my_color:
            raise ValueError('现在不是我的回合')
        self.gs.play(idx)
        self._pull_knives()
        return self.gs

    # ---------------- 查询 ----------------
    def my_turn(self):
        return self.gs.to_move == self.my_color

    def i_have_knife(self):
        return self.gs.to_move == self.my_color and self.gs.cur_knife

    def opp_hazard(self):
        """对手下一回合拿刀的概率。"""
        opp = 3 - self.my_color
        s = self.gs.move_number + 1
        return knife_hazard(s, self.gs.knives_left[opp], self.gs.window)

    def state(self):
        gs = self.gs
        return {
            'to_move': 'B' if gs.to_move == BLACK else 'W',
            'my_color': 'B' if self.my_color == BLACK else 'W',
            'my_turn': self.my_turn(),
            'move_number': gs.move_number,
            'knives_mine': gs.knives_left[self.my_color],
            'knives_opp': gs.knives_left[3 - self.my_color],
            'cur_knife': bool(gs.cur_knife),
            'pending_second': bool(gs.pending_second),
            'i_have_knife': self.i_have_knife(),
            'opp_knife_p': self.opp_hazard(),
            'komi': gs.komi,
            'board': board_matrix(gs),
            'moves': [(('B' if c == BLACK else 'W'), (None if m is None else idx_to_coord(m)))
                      for c, m in gs.moves],
            'result': gs.result,
            'deadlock': gs.deadlock,
        }


def board_matrix(gs):
    """9×9 矩阵，0=空 1=黑 2=白。"""
    rows = []
    for y in range(9):
        row = []
        for x in range(9):
            row.append(gs.board.b[to_idx(x, y)])
        rows.append(row)
    return rows


LETTERS = 'ABCDEFGHJ'      # 围棋惯例：跳过 I


def idx_to_coord(idx):
    """内部索引 -> 围棋坐标（行号从下往上数，第 1 行在最下方）。"""
    if idx is None or idx < 0:
        return 'pass'
    x, y = XY[idx]
    return '%s%d' % (LETTERS[x], 9 - y)


def parse_coord(s):
    """'D4' / 'd4' / '4,4'(0基) -> idx。"""
    s = str(s).strip().upper()
    if not s:
        return None
    if ',' in s:
        a, b = s.split(',')
        return to_idx(int(a), int(b))
    ch = s[0]
    if ch not in LETTERS:
        raise ValueError('坐标不合法: %s' % s)
    x = LETTERS.index(ch)
    # 第 1 行在最下方，内部行号 y 从上方 0 开始
    y = 9 - int(s[1:])
    if not (0 <= x < 9 and 0 <= y < 9):
        raise ValueError('坐标超出棋盘: %s' % s)
    return to_idx(x, y)


# ---------------------------------------------------------------- 建议引擎

class Advisor:
    """把 Situation 变成落子建议。

    `suggest()` 返回的结构刻意做得很"可读"——因为在野狐上，你需要的是
    「下哪里、为什么、风险在哪」，而不是一堆数字。
    """

    def __init__(self, playouts=800, net=None, netpath=None, policy_path=None,
                 mode='hidden', knife_aware=True, robust=1.0, seed=0,
                 value_alpha=1.0, nn_blend=0.3):
        self.playouts = playouts
        self.net = net
        if net is None and netpath:
            from .nn import Net
            self.net = Net.load(netpath)
        pol = None
        if self.net is None and policy_path:
            from .policy import Policy
            pol = Policy(seed)
            try:
                pol.load(policy_path)
            except Exception:
                pass
        self.agent = Agent(playouts=playouts, mode=mode, policy=pol,
                           knife_aware=knife_aware, robust=robust, seed=seed,
                           net=self.net, value_alpha=value_alpha,
                           nn_blend=nn_blend)

    def suggest(self, sit, playouts=None):
        if not sit.my_turn():
            raise ValueError('还没轮到我们下棋')
        n = playouts or self.playouts
        gs = sit.gs
        seq = self.agent.think(gs, playouts=n)
        info = self.agent.last_info
        gs2 = gs.clone()
        out = {
            'moves': [idx_to_coord(m) if m is not None and m >= 0 else 'pass'
                      for m in seq],
            'is_knife_turn': bool(gs.cur_knife),
            # root.q() 是「目差」尺度的期望值，用 logistic 映射成胜率。
            # 不要写成 0.5*(1+sigmoid(x))——那会把均势算成 75%。
            'winrate': _sigmoid(info.get('score_lead', 0.0) / 6.0),
            'lead': info.get('score_lead', 0.0),
            'playouts': info.get('playouts', 0),
            'time': info.get('time', 0.0),
            'knife_p': info.get('knife_p', 0.0),
            'opp_knife_p': sit.opp_hazard(),
            'candidates': [],
            'warning': '',
        }
        for mv, p, q, nn in info.get('dist', [])[:6]:
            out['candidates'].append({
                'move': idx_to_coord(mv) if mv is not None and mv >= 0 else 'pass',
                'visit_pct': round(100 * p, 1),
                'q': round(q, 2),
                'visits': nn,
            })
        # 关键提醒
        warns = []
        if gs.cur_knife:
            warns.append('本回合你有飞刀：必须连下两手，第二手不能停。')
            if len(out['moves']) >= 2:
                warns.append('两手要配合：第一手做准备工作，第二手取利。')
        elif sit.opp_hazard() > 0.35:
            warns.append('对手有 %.0f%% 概率拿到飞刀：避免留下可被双打的薄块。'
                         % (100 * sit.opp_hazard()))
        if info.get('knife_p', 0) > 0.5 and not gs.cur_knife:
            warns.append('你本回合有 %.0f%% 概率拿到飞刀，可考虑下"两手都成立"的着手。'
                         % (100 * info.get('knife_p', 0)))
        out['warning'] = ' '.join(warns)
        return out


def _sigmoid(x):
    import math
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))
