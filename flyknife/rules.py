"""野狐「九路飞刀」规则引擎。

规则要点（依据野狐围棋 2021-12-27 上线的「九路飞刀」模式）：
  * 9 路棋盘，开局自动摆出中央「扭十字」座子，逼迫双方立即近身缠斗。
  * 第 11~40 手之间，双方各有 2 把「飞刀」；何时出现由系统随机决定，
    出现的那一回合该方连下两手（第二手俗称"飞刀"）。
  * 飞刀必须当场用掉（不能保留），飞刀回合必须下满两手。
  * 飞刀可以连续出现（黑白黑白 / 黑白白黑 都合法）。
  * 双方飞刀用完之前不能申请数子/智能裁判，双方停一手也不会自动终局。
  * 飞刀对局不计入升降级（与本引擎无关，仅记录）。
  * 计分：中国规则数子（面积计分）。

本模块把"随机发刀"抽象成两种对局视角：
  mode='hidden' —— 与真实平台一致：AI 只知道"还剩几把刀"，不知道何时发；
  mode='open'   —— 发刀表对双方公开（用于分析/复盘/实验对照）；
  mode='off'    —— 无飞刀，退化成普通 9 路（用于对照基准）。
"""
import random

from .board import (BLACK, EMPTY, WHITE, Board, POINTS, score_with_dead,
                    to_ascii)
from .eval import Pos

KNIFE_START = 11
KNIFE_END = 40
KNIVES_PER_SIDE = 2


class IllegalMove(Exception):
    pass


def knife_hazard(stone_no, knives_left, window=(KNIFE_START, KNIFE_END)):
    """当前回合"系统发刀"的概率。

    真实机制是：把每方 2 把刀均匀随机撒在窗口内该方自己的回合上。
    因此给定"还剩 k 把刀 / 窗口内还剩 R 个本方回合"，本回合发刀概率 = k / R。
    这是精确的后验概率（不是拍脑袋的常数），AI 的期望值推断就建立在它上面。
    """
    if knives_left <= 0:
        return 0.0
    lo, hi = window
    if stone_no < lo or stone_no > hi:
        return 0.0
    remaining = (hi - stone_no) // 2 + 1
    if remaining <= knives_left:
        return 1.0
    return knives_left / float(remaining)


class GameState:
    def __init__(self, komi=6.5, mode='hidden', seed=None, crosscut=True,
                 window=(KNIFE_START, KNIFE_END), per_side=KNIVES_PER_SIDE,
                 max_stones=400):
        self.board = Board()
        self.search_pos = Pos()
        self.search_hist = set()
        self.komi = komi
        self.mode = mode
        self.window = window
        self.max_stones = max_stones
        self.rng = random.Random(seed)
        n = per_side if mode != 'off' else 0
        self.knives_left = {BLACK: n, WHITE: n}
        self.to_move = BLACK
        self.move_number = 0          # 已落子数（不含座子）
        self.passes = 0
        self.cur_knife = False        # 本回合是否为飞刀回合
        self.pending_second = False   # 飞刀回合第一手已下，还欠一手
        self.history = set()
        self.moves = []               # [(color, idx or None)]
        self.knife_log = []           # [(color, stone_no)]
        self.result = None
        self.deadlock = 0
        # open 模式：预先抽定"本方窗口内第几个回合发刀"
        max_ord = (window[1] - window[0] + 1) // 2
        self.open_ord = {BLACK: set(), WHITE: set()}
        if mode == 'open' and per_side:
            for c in (BLACK, WHITE):
                self.open_ord[c] = set(self.rng.sample(range(max_ord), per_side))
        self.turn_ord = {BLACK: -1, WHITE: -1}
        if crosscut:
            self._setup_crosscut()
        self.history.add(self.board.zobrist())
        self.search_hist.add(self.search_pos.zob)
        self._begin_turn()

    # ---------- 开局 ----------
    def _setup_crosscut(self):
        """中央扭十字：黑(4,4)(5,5) 白(4,5)(5,4)（0 基坐标）。"""
        from .board import to_idx
        for (x, y), c in (((4, 4), BLACK), ((5, 5), BLACK),
                          ((4, 5), WHITE), ((5, 4), WHITE)):
            self.board.b[to_idx(x, y)] = c
            self.search_pos.make(to_idx(x, y), c)

    # ---------- 回合管理 ----------
    def _begin_turn(self):
        self.cur_knife = False
        c = self.to_move
        if self.mode == 'off' or self.knives_left[c] <= 0:
            return
        s = self.move_number + 1
        lo, hi = self.window
        if s > hi:
            # 窗口已过：未用的飞刀**作废**。
            # 野狐规则是「随机发放，必须当场使用，否则过期作废」，所以
            # 第 40 手之后手里剩下的刀不可能再发出来。旧实现忘了清账，
            # 导致 `_check_end` 永远等不到「双方刀数为 0」，双方停一手也
            # 不终局 -> 棋局一路填满到 max_stones，训练标签全是 |score|≈60
            # 的病理样本（v2 数据集 47% 属于此类）。
            self.knives_left[c] = 0
            return
        if lo <= s <= hi:
            self.turn_ord[c] += 1
        if self.mode == 'open':
            if lo <= s <= hi and self.turn_ord[c] in self.open_ord[c]:
                self.cur_knife = True
        else:
            p = knife_hazard(s, self.knives_left[c], self.window)
            if p > 0 and self.rng.random() < p:
                self.cur_knife = True

    def _end_turn(self):
        self.to_move = 3 - self.to_move
        self._begin_turn()

    def knife_prob(self, color=None):
        """公开信息下，该方"本回合拿到飞刀"的概率。"""
        c = self.to_move if color is None else color
        if self.mode == 'off':
            return 0.0
        if self.mode == 'open':
            return 1.0 if self.cur_knife else 0.0
        return knife_hazard(self.move_number + 1, self.knives_left[c], self.window)

    def knife_prob_other(self):
        """对手"下一个回合"拿到飞刀的概率（用于防守性判断）。"""
        opp = 3 - self.to_move
        s = self.move_number + 1
        return knife_hazard(s, self.knives_left[opp], self.window)

    # ---------- 信息可见性 ----------
    def knows_knife(self, color):
        """该方此刻是否**确定**自己拿到飞刀。

        真实平台上，系统发刀时当场提示该方“本回合下两手”，所以
        自己这一手是不是飞刀永远是已知的；未知的是**未来**会不会有刀，
        以及对手什么时候有刀。这两件事才是 hidden 模式要建模的。
        """
        return bool(self.cur_knife and color == self.to_move)

    def knife_prob_for_opponent(self, color):
        """从 color 的视角，估计对手下一个回合发刀的概率。"""
        opp = 3 - color
        # 对手下一回合的落子序号：若现在轮到 color，对手是 +1
        s = self.move_number + (2 if color == self.to_move else 1)
        return knife_hazard(s, self.knives_left[opp], self.window)

    def knife_outlook(self, color, turns=4):
        """color 在接下来 turns 个本方回合内至少拿到一把刀的概率。

        这是 AI 的“飞刀期望层”核心：单回合 hazard 独立相乘，
        得到“我后面还有刀可指望”的信念，供评估函数折现。
        """
        k = self.knives_left[color]
        if self.mode == 'off' or k <= 0:
            return 0.0
        s = self.move_number + (1 if color == self.to_move else 2)
        p_none = 1.0
        for _ in range(turns):
            h = knife_hazard(s, k, self.window)
            p_none *= (1.0 - h)
            if h >= 1.0:
                break
            s += 2
        return 1.0 - p_none

    # ---------- 落子 ----------
    def legal_moves(self):
        return self.board.legal_moves(self.to_move)

    def play(self, idx):
        """落子；idx=None 表示弃一手。返回 (color, idx)。"""
        if self.result is not None:
            raise IllegalMove('对局已结束')
        color = self.to_move
        if idx is not None and idx < 0:
            idx = None          # 搜索层用 -1 表示 pass，规则层统一成 None
        if idx is None:
            self.passes += 1
            self.moves.append((color, None))
        else:
            if self.board.b[idx] != EMPTY:
                raise IllegalMove('该点已有子')
            rec = self.board.try_play(idx, color)
            if rec is None:
                raise IllegalMove('非法着手（自杀/打劫）')
            h = self.board.zobrist()
            if h in self.history:
                self.board.undo(rec)
                raise IllegalMove('全局同形（超级劫）')
            self.history.add(h)
            self.search_pos.make(idx, color)
            self.search_hist.add(self.search_pos.zob)
            self.move_number += 1
            self.passes = 0
            self.moves.append((color, idx))
        if self.pending_second:
            self.pending_second = False
            self._end_turn()
        elif self.cur_knife:
            self.knives_left[color] -= 1
            self.knife_log.append((color, self.move_number))
            self.pending_second = True
        else:
            self._end_turn()
        self._check_end()
        return color, idx

    def play_knife_turn(self, a, b=None):
        """一次下完整个飞刀回合（第一手 a，第二手 b）。"""
        self.play(a)
        if b is not None and self.pending_second:
            self.play(b)

    # ---------- 终局 ----------
    def _check_end(self):
        if self.result is not None:
            return
        if self.passes >= 2:
            if self.knives_left[BLACK] == 0 and self.knives_left[WHITE] == 0:
                self.result = self.score_result()
                return
            # 规则：飞刀没用完，双方停一手也不终局
            self.passes = 0
            self.deadlock += 1
            if self.deadlock > 30:
                self.result = self.score_result()
                return
        if self.move_number >= self.max_stones:
            self.result = self.score_result()

    def score_result(self):
        # 用带死子清理的面积计分：直接数子会把气尽的死棋当活子，
        # 导致"自报领先却输"的系统性偏差。
        black, white, dead = score_with_dead(self.board.b, self.komi)
        w = white + self.komi
        if black > w:
            winner = BLACK
        elif w > black:
            winner = WHITE
        else:
            winner = 0
        return {'black': black, 'white': w, 'winner': winner,
                'diff': abs(black - w), 'komi': self.komi,
                'dead': len(dead)}

    # ---------- 展示 ----------
    def to_ascii(self):
        head = 'move=%d to_move=%s knife=%s pending2=%s knives_left B%d W%d' % (
            self.move_number, 'B' if self.to_move == BLACK else 'W',
            self.cur_knife, self.pending_second,
            self.knives_left[BLACK], self.knives_left[WHITE])
        return head + '\n' + to_ascii(self.board)

    def clone(self):
        import copy
        return copy.deepcopy(self)
