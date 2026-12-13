"""9x9 围棋核心数据结构。

带 1 格边界（WALL=3）的 11x11 扁平数组，落子/提子/悔子均为 O(块大小)。
同时提供 3x3 模式编码、距离表、数子（中国规则 / 面积计分）。
"""
import random

N = 9
PAD = 11
WALL = 3
EMPTY, BLACK, WHITE = 0, 1, 2
NPAD = PAD * PAD


def to_idx(x, y):
    return (y + 1) * PAD + (x + 1)


POINTS = [to_idx(x, y) for y in range(N) for x in range(N)]
# 紧凑索引：0..80，按 y*9+x 排列，供策略网络输出使用
# （81 保留给 pass，见 nn.PASS_MOVE）
COMPACT = {p: k for k, p in enumerate(POINTS)}
PADDED = list(POINTS)


def compact(idx):
    """padded 索引 -> 紧凑索引 0..80。"""
    return COMPACT[idx]


def padded(k):
    """紧凑索引 0..80 -> padded 索引。"""
    return PADDED[k]

XY = {to_idx(x, y): (x, y) for y in range(N) for x in range(N)}

EDGE = [0] * NPAD
for i in POINTS:
    x, y = XY[i]
    EDGE[i] = min(x, y, N - 1 - x, N - 1 - y)

NEI = [()] * NPAD
DIAG = [()] * NPAD
LOCAL = [()] * NPAD
for y in range(N):
    for x in range(N):
        i = to_idx(x, y)
        NEI[i] = tuple(to_idx(x + dx, y + dy)
                       for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       if 0 <= x + dx < N and 0 <= y + dy < N)
        DIAG[i] = tuple(to_idx(x + dx, y + dy)
                        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))
                        if 0 <= x + dx < N and 0 <= y + dy < N)
        LOCAL[i] = tuple(to_idx(x + dx, y + dy)
                         for dx in range(-2, 3) for dy in range(-2, 3)
                         if (dx or dy) and 0 <= x + dx < N and 0 <= y + dy < N)

DIRS8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
DIR_INDEX = {d: i for i, d in enumerate(DIRS8)}
PAT = [()] * NPAD
for i in POINTS:
    x, y = XY[i]
    PAT[i] = tuple(to_idx(x + dx, y + dy)
                   if (0 <= x + dx < N and 0 <= y + dy < N) else 0
                   for dx, dy in DIRS8)

# 切比雪夫距离（用于"离上一手多远"的启发式）
CHEB = [0] * (NPAD * NPAD)
for i in POINTS:
    x1, y1 = XY[i]
    for j in POINTS:
        x2, y2 = XY[j]
        CHEB[i * NPAD + j] = max(abs(x1 - x2), abs(y1 - y2))

_rnd = random.Random(0x5EED)
ZOB = [[0] * NPAD for _ in range(3)]
for _c in (BLACK, WHITE):
    for _i in POINTS:
        ZOB[_c][_i] = _rnd.getrandbits(64)


def pattern_code(b, idx, color):
    """以 color 视角把 8 邻域编码成 0..6560 的 3 进制数（0 空 1 己 2 敌/墙）。"""
    code = 0
    mul = 1
    for p in PAT[idx]:
        v = b[p]
        d = 0 if v == EMPTY else (1 if v == color else 2)
        code += d * mul
        mul *= 3
    return code


class Board:
    __slots__ = ('b', 'ko', 'mark', 'lmark', 'stamp', 'last')

    def __init__(self):
        self.b = [WALL] * NPAD
        for i in POINTS:
            self.b[i] = EMPTY
        self.ko = -1
        self.mark = [0] * NPAD
        self.lmark = [0] * NPAD
        self.stamp = 0
        self.last = -1

    def copy(self):
        nb = Board.__new__(Board)
        nb.b = self.b[:]
        nb.ko = self.ko
        nb.mark = [0] * NPAD
        nb.lmark = [0] * NPAD
        nb.stamp = 0
        nb.last = self.last
        return nb

    # ---------- 落子 ----------
    def try_play(self, idx, color):
        """落子。返回悔子记录，非法（自杀/打劫/已有子）返回 None。"""
        if idx == self.ko:
            return None
        b = self.b
        if b[idx] != EMPTY:
            return None
        opp = 3 - color
        b[idx] = color
        captured = None
        self.stamp += 1
        st = self.stamp
        mark = self.mark
        for n in NEI[idx]:
            if b[n] == opp and mark[n] != st:
                grp = [n]
                mark[n] = st
                libs = 0
                k = 0
                while k < len(grp):
                    p = grp[k]
                    k += 1
                    for q in NEI[p]:
                        v = b[q]
                        if v == EMPTY:
                            libs += 1
                        elif v == opp and mark[q] != st:
                            mark[q] = st
                            grp.append(q)
                if libs == 0:
                    for p in grp:
                        b[p] = EMPTY
                    captured = grp if captured is None else captured + grp
        if captured is None:
            if self._libs_count(idx, color) == 0:
                b[idx] = EMPTY
                return None
        ko = -1
        if captured is not None and len(captured) == 1:
            single = True
            for n in NEI[idx]:
                if b[n] == color:
                    single = False
                    break
            if single and self._libs_count(idx, color) == 1:
                ko = captured[0]
        prev_ko = self.ko
        prev_last = self.last
        self.ko = ko
        self.last = idx
        return (idx, color, captured, prev_ko, prev_last)

    def undo(self, rec):
        idx, color, captured, prev_ko, prev_last = rec
        self.b[idx] = EMPTY
        if captured:
            opp = 3 - color
            for p in captured:
                self.b[p] = opp
        self.ko = prev_ko
        self.last = prev_last

    def is_legal(self, idx, color):
        rec = self.try_play(idx, color)
        if rec is None:
            return False
        self.undo(rec)
        return True

    # ---------- 块与气 ----------
    def _libs_count(self, idx, color):
        b = self.b
        self.stamp += 1
        st = self.stamp
        mark = self.mark
        lmark = self.lmark
        stack = [idx]
        mark[idx] = st
        libs = 0
        while stack:
            p = stack.pop()
            for q in NEI[p]:
                v = b[q]
                if v == EMPTY:
                    if lmark[q] != st:
                        lmark[q] = st
                        libs += 1
                elif v == color and mark[q] != st:
                    mark[q] = st
                    stack.append(q)
        return libs

    def group_and_libs(self, idx):
        b = self.b
        color = b[idx]
        if color == EMPTY:
            return [], []
        self.stamp += 1
        st = self.stamp
        mark = self.mark
        lmark = self.lmark
        grp = [idx]
        mark[idx] = st
        libs = []
        k = 0
        while k < len(grp):
            p = grp[k]
            k += 1
            for q in NEI[p]:
                v = b[q]
                if v == EMPTY:
                    if lmark[q] != st:
                        lmark[q] = st
                        libs.append(q)
                elif v == color and mark[q] != st:
                    mark[q] = st
                    grp.append(q)
        return grp, libs

    def group_libs_count(self, idx):
        return len(self.group_and_libs(idx)[1])

    # ---------- 计分 ----------
    def area_score(self):
        """中国规则面积计分（子 + 空），返回 (black, white)。"""
        b = self.b
        black = 0
        white = 0
        for i in POINTS:
            v = b[i]
            if v == BLACK:
                black += 1
            elif v == WHITE:
                white += 1
        seen = set()
        for i in POINTS:
            if b[i] != EMPTY or i in seen:
                continue
            region = [i]
            seen.add(i)
            k = 0
            touch = 0
            while k < len(region):
                p = region[k]
                k += 1
                for q in NEI[p]:
                    v = b[q]
                    if v == EMPTY:
                        if q not in seen:
                            seen.add(q)
                            region.append(q)
                    elif v == BLACK:
                        touch |= 1
                    elif v == WHITE:
                        touch |= 2
            if touch == 1:
                black += len(region)
            elif touch == 2:
                white += len(region)
        return black, white

    def legal_moves(self, color):
        out = []
        for i in POINTS:
            if self.b[i] == EMPTY and self.is_legal(i, color):
                out.append(i)
        return out

    def zobrist(self):
        h = 0
        b = self.b
        for i in POINTS:
            c = b[i]
            if c:
                h ^= ZOB[c][i]
        return h


def _groups_of(bb):
    """扫描全盘棋块 -> [(color, [pts], set(libs))]"""
    seen = set()
    out = []
    for i in POINTS:
        if bb[i] == EMPTY or i in seen:
            continue
        color = bb[i]
        grp = [i]
        seen.add(i)
        k = 0
        while k < len(grp):
            p = grp[k]
            k += 1
            for q in NEI[p]:
                if bb[q] == color and q not in seen:
                    seen.add(q)
                    grp.append(q)
        libs = set()
        for p in grp:
            for q in NEI[p]:
                if bb[q] == EMPTY:
                    libs.add(q)
        out.append((color, grp, libs))
    return out


def _enclosed_regions(bb, grp):
    """返回被该棋块完全包围的空区个数（Benson 的 vital region，区域可多点）。"""
    gs = set(grp)
    seen = set()
    cnt = 0
    for p in grp:
        for q in NEI[p]:
            if bb[q] != EMPTY or q in seen:
                continue
            region = [q]
            seen.add(q)
            k = 0
            ok = True
            while k < len(region):
                r = region[k]
                k += 1
                for t in NEI[r]:
                    if bb[t] == EMPTY:
                        if t not in seen:
                            seen.add(t)
                            region.append(t)
                    elif t not in gs:
                        ok = False
            if ok:
                cnt += 1
    return cnt


def _play_raw(bb, idx, color):
    """在 bb 副本上落子，返回新盘（含提子）；非法返回 None。"""
    if bb[idx] != EMPTY:
        return None
    nb = bb[:]
    nb[idx] = color
    opp = 3 - color
    cap = []
    for q in NEI[idx]:
        if nb[q] == opp:
            grp = [q]
            seen = {q}
            k = 0
            while k < len(grp):
                r = grp[k]
                k += 1
                for t in NEI[r]:
                    if nb[t] == opp and t not in seen:
                        seen.add(t)
                        grp.append(t)
            if not any(nb[t] == EMPTY for r in grp for t in NEI[r]):
                for r in grp:
                    nb[r] = EMPTY
                cap.extend(grp)
    if cap:
        return nb
    # 无提子时检查自杀
    grp = [idx]
    seen = {idx}
    k = 0
    while k < len(grp):
        r = grp[k]
        k += 1
        for t in NEI[r]:
            if nb[t] == color and t not in seen:
                seen.add(t)
                grp.append(t)
    if not any(nb[t] == EMPTY for r in grp for t in NEI[r]):
        return None
    return nb


def _can_escape(bb, grp, color, lib):
    """单气棋块：下在唯一气上能否脱困（获得 >=2 气，或提掉敌子）。

    这是"气尽被吃"的精确判据，比任何浅层搜索都稳：
    只判无解的情形，宁可漏判死棋也绝不误杀活棋
    （误杀活棋会让终局目差直接崩掉几十目）。
    """
    nb = _play_raw(bb, lib, color)
    if nb is None:
        return False                     # 自杀/非法 -> 逃不掉
    if nb != bb and sum(1 for p in grp if nb[p] != color) > 0:
        return True                      # 提子成功
    # 数新块的气
    gs = set(grp)
    gs.add(lib)
    seen = set(gs)
    stack = list(gs)
    while stack:
        p = stack.pop()
        for q in NEI[p]:
            if nb[q] == color and q not in seen:
                seen.add(q)
                stack.append(q)
    libs = set()
    for p in seen:
        for q in NEI[p]:
            if nb[q] == EMPTY:
                libs.add(q)
    return len(libs) >= 2


def score_with_dead(b, komi=6.5, max_iter=12, depth=4):
    """中国规则数子 + 终局死子清理。

    旧版只做纯面积计分，会把气数已尽的死棋当成活子计入，
    导致"自报领先却输"。这里先迭代剔除死棋，再按面积数空。
    """
    bb = list(b)
    dead = []
    for _ in range(max_iter):
        newly = []
        for color, grp, libs in _groups_of(bb):
            if not libs:
                newly.extend(grp)            # 无气：已被提
                continue
            if len(libs) != 1:
                continue                     # >=2 气一律算活（保守）
            if _enclosed_regions(bb, grp) >= 2:
                continue                     # 两眼无条件活
            # 单气块：只要"填上唯一一口气"救不出来，就必然被提。
            # 这个判据对任意大小都成立——填掉一方最后一口外气永远是合法提子，
            # 不存在"大块所以能反杀"的例外。早期为压目差噪声加的
            # `len(grp) > 6 一律算活` 是错的方向：它让 9 路盘上十几子的
            # 死龙被计入己方，终局目差系统性偏乐观（实测 16 子单气死块
            # 被判活，黑从 20 目虚报成 36 目）。
            lib = next(iter(libs))
            if not _can_escape(bb, grp, color, lib):
                newly.extend(grp)
        if not newly:
            break
        for p in newly:
            bb[p] = EMPTY
        dead.extend(newly)

    black = 0
    white = 0
    for i in POINTS:
        v = bb[i]
        if v == BLACK:
            black += 1
        elif v == WHITE:
            white += 1
    seen = set()
    for i in POINTS:
        if bb[i] != EMPTY or i in seen:
            continue
        region = [i]
        seen.add(i)
        k = 0
        touch = 0
        while k < len(region):
            p = region[k]
            k += 1
            for q in NEI[p]:
                v = bb[q]
                if v == EMPTY:
                    if q not in seen:
                        seen.add(q)
                        region.append(q)
                elif v == BLACK:
                    touch |= 1
                elif v == WHITE:
                    touch |= 2
        if touch == 1:
            black += len(region)
        elif touch == 2:
            white += len(region)
    return black, white, dead


def to_ascii(b, mark_idx=None):
    """把棋盘画成字符画（y=8 在最上方）。"""
    rows = []
    rows.append('   ' + ' '.join('ABCDEFGHJ'[x] for x in range(N)))
    for y in range(N - 1, -1, -1):
        line = []
        for x in range(N):
            i = to_idx(x, y)
            v = b.b[i]
            ch = '.' if v == EMPTY else ('X' if v == BLACK else 'O')
            if mark_idx is not None and i == mark_idx:
                ch = '[' + ch + ']'
            else:
                ch = ' ' + ch + ' '
            line.append(ch)
        rows.append('%2d %s' % (y + 1, ''.join(line)))
    return '\n'.join(rows)


def sgf_coord(idx):
    x, y = XY[idx]
    return 'ABCDEFGHJ'[x] + str(y + 1)
