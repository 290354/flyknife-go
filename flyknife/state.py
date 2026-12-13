"""搜索用局面：纯棋盘状态（提子/打劫/自杀/超级劫），回合结构交给搜索层。"""
from .board import BLACK, EMPTY, POINTS, WHITE
from .eval import Pos


class SState:
    """可回退局面。make(idx) 只落一子，不处理飞刀/回合轮换。"""

    __slots__ = ('pos', 'to_move', 'passes', 'move_no', 'hist',
                 'kb', 'kw', 'pending', 'cur_knife')

    def __init__(self, pos=None):
        self.pos = pos if pos is not None else Pos()
        self.to_move = BLACK
        self.passes = 0
        self.move_no = 0
        self.hist = {self.pos.zob}
        self.kb = 2
        self.kw = 2
        self.pending = False
        self.cur_knife = False

    def copy(self):
        s = SState.__new__(SState)
        s.pos = self.pos.copy()
        s.to_move = self.to_move
        s.passes = self.passes
        s.move_no = self.move_no
        s.hist = set(self.hist)
        s.kb = self.kb
        s.kw = self.kw
        s.pending = self.pending
        s.cur_knife = self.cur_knife
        return s

    def make(self, idx):
        """落一子；idx=None 为弃一手。返回悔子记录（弃手返回 True）。"""
        if idx is None:
            self.passes += 1
            return True
        pos = self.pos
        if pos.b[idx] != EMPTY or idx == pos.ko:
            return None
        rec = pos.make(idx, self.to_move)
        if rec is None:
            return None
        if pos.zob in self.hist:
            pos.unmake(rec)
            return None
        self.hist.add(pos.zob)
        self.move_no += 1
        self.passes = 0
        return rec

    def unmake(self, rec):
        if rec is True:
            self.passes -= 1
            return
        self.hist.discard(self.pos.zob)
        self.move_no -= 1
        self.pos.unmake(rec)

    def end_turn(self):
        self.to_move = 3 - self.to_move

    def legal(self):
        pos = self.pos
        ko = pos.ko
        b = pos.b
        c = self.to_move
        out = []
        for i in POINTS:
            if b[i] == EMPTY and i != ko and pos.is_legal(i, c):
                out.append(i)
        return out

    def is_legal(self, idx):
        pos = self.pos
        if pos.b[idx] != EMPTY or idx == pos.ko:
            return False
        return pos.is_legal(idx, self.to_move)

    def score(self, komi):
        from .board import score_with_dead
        bb, ww, dead = score_with_dead(self.pos.b, komi)
        return bb - ww - komi
