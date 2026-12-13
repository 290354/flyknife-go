"""增量式局面表示 + 静态评估函数。

设计要点（借鉴 KataGo / Pachi 的思路，但完全手写、零依赖）：

1. 影响势（influence）用增量维护：每落一子只更新 81 个格子的势场，
   评估时用 LUT 化的 sigmoid 把势场差异映射成"归属概率"，求和得到面积估计。
2. 棋块安全：气数 + 真眼 + 征子（ladder）读取。9 路盘上征子极其常见，
   必须专门读，否则评估会在对杀中崩掉。
3. 飞刀项：手里未用的飞刀是有价值的（等价于一次额外先手），
   其价值随局面"温度"变化 —— 战斗越激烈，双下一手越值钱。
"""
from .board import (BLACK, EMPTY, NPAD, POINTS, WHITE, Board, NEI, DIAG,
                    EDGE, XY, to_idx, ZOB)

AREA = 81.0
WALLS = 4 * 9 + 4 * 8          # 9 路盘的一线总数 68

# ---- 影响核（半径截断，加速）----
# 切比雪夫半径 R 的线性核：w(d) = (R+1-d)/R，d 为切比雪夫距离。
# 标定实验（14 局自对弈、终局局面）显示终局目差 MAE：
#   高斯核 1/(1+0.6d2) = 3.56 目；R3 = 0.82；R2 线性核 = 0.41 目。
# 半径 2 的核既贴合"围空靠紧贴"的真实围棋几何，又避免远距离势场互相污染。
INF_R = 2
_K = []
for i in range(NPAD):
    lst = []
    if i in XY:
        x1, y1 = XY[i]
        for j in XY:
            x2, y2 = XY[j]
            d = max(abs(x1 - x2), abs(y1 - y2))
            if d == 0:
                lst.append((j, 1.0))
            elif d <= INF_R:
                lst.append((j, (INF_R + 1 - d) / float(INF_R)))
    _K.append(tuple(lst))
_KP = [tuple(p for p, _ in row) for row in _K]
_KF = [tuple(v for _, v in row) for row in _K]

# 8 邻域模式编码（0 空 / 1 己 / 2 敌或墙），供策略先验使用
from .board import PAT  # noqa: E402


def pattern_code(b, idx, color):
    """把 idx 周围 8 格编码成 0..6560 的 3 进制数。"""
    code = 0
    mul = 1
    for p in PAT[idx]:
        if p == 0:
            code += 2 * mul
        else:
            v = b[p]
            if v == EMPTY:
                d = 0
            elif v == color:
                d = 1
            else:
                d = 2
            code += d * mul
        mul *= 3
    return code

# ---- sigmoid LUT ----
_T = 1.9
_LUT_SCALE = 32
_LUT_LO = -2048
_LUT = []
for v in range(_LUT_LO, 2048):
    x = v / float(_LUT_SCALE)
    _LUT.append(1.0 / (1.0 + 2.718281828459045 ** (-x / _T)))


def _sig(v):
    k = int(v * _LUT_SCALE)
    if k < _LUT_LO:
        return 0.0
    if k >= 2047:
        return 1.0
    return _LUT[k - _LUT_LO]


class Pos:
    """棋盘 + 增量势场。make/unmake 为 O(81)。"""
    __slots__ = ('b', 'ib', 'iw', 'ko', 'hist', 'last', 'mark', 'lmark',
                 'stamp', 'nstones', 'zob')

    def __init__(self, src=None):
        if src is None:
            self.b = [3] * NPAD
            for i in POINTS:
                self.b[i] = EMPTY
            self.ib = [0.0] * NPAD
            self.iw = [0.0] * NPAD
            self.ko = -1
            self.hist = set()
            self.last = -1
            self.nstones = 0
            self.zob = 0
        else:
            self.b = src.b[:]
            self.ib = src.ib[:]
            self.iw = src.iw[:]
            self.ko = src.ko
            self.hist = set(src.hist)
            self.last = src.last
            self.nstones = src.nstones
            self.zob = src.zob
        self.mark = [0] * NPAD
        self.lmark = [0] * NPAD
        self.stamp = 0

    def copy(self):
        return Pos(self)

    # ---------- 落子 ----------
    def make(self, idx, color):
        b = self.b
        if b[idx] != EMPTY:
            return None
        tr = self.ib is not None
        opp = 3 - color
        b[idx] = color
        K = _KP[idx]
        KV = _KF[idx]
        if tr:
            if color == BLACK:
                ib = self.ib
                for k in range(len(K)):
                    ib[K[k]] += KV[k]
            else:
                iw = self.iw
                for k in range(len(K)):
                    iw[K[k]] += KV[k]
        self.nstones += 1
        captured = None
        self.stamp += 1
        st = self.stamp
        mark = self.mark
        for n in NEI[idx]:
            if b[n] == opp and mark[n] != st:
                grp = [n]
                mark[n] = st
                k = 0
                libs = 0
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
                    captured = grp if captured is None else captured + grp
        if captured is None:
            if self._libs(idx, color) == 0:
                b[idx] = EMPTY
                self.nstones -= 1
                if tr:
                    if color == BLACK:
                        ib = self.ib
                        for k in range(len(K)):
                            ib[K[k]] -= KV[k]
                    else:
                        iw = self.iw
                        for k in range(len(K)):
                            iw[K[k]] -= KV[k]
                return None
        prev_zob = self.zob
        if captured:
            for p in captured:
                b[p] = EMPTY
                self.nstones -= 1
                if tr:
                    KP = _KP[p]
                    KV2 = _KF[p]
                    if color == BLACK:
                        iw = self.iw
                        for k in range(len(KP)):
                            iw[KP[k]] -= KV2[k]
                    else:
                        ib = self.ib
                        for k in range(len(KP)):
                            ib[KP[k]] -= KV2[k]
                self.zob ^= ZOB[opp][p]
        self.zob ^= ZOB[color][idx]
        ko = -1
        if captured is not None and len(captured) == 1:
            single = True
            for n in NEI[idx]:
                if b[n] == color:
                    single = False
                    break
            if single and self._libs(idx, color) == 1:
                ko = captured[0]
        prev_ko = self.ko
        prev_last = self.last
        self.ko = ko
        self.last = idx
        return (idx, color, captured, prev_ko, prev_last, prev_zob)

    def unmake(self, rec):
        idx, color, captured, prev_ko, prev_last, prev_zob = rec
        b = self.b
        tr = self.ib is not None
        b[idx] = EMPTY
        self.nstones -= 1
        if tr:
            K = _KP[idx]
            KV = _KF[idx]
            if color == BLACK:
                ib = self.ib
                for k in range(len(K)):
                    ib[K[k]] -= KV[k]
            else:
                iw = self.iw
                for k in range(len(K)):
                    iw[K[k]] -= KV[k]
        if captured:
            opp = 3 - color
            for p in captured:
                b[p] = opp
                self.nstones += 1
                if tr:
                    KP = _KP[p]
                    KV2 = _KF[p]
                    if color == BLACK:
                        iw = self.iw
                        for k in range(len(KP)):
                            iw[KP[k]] += KV2[k]
                    else:
                        ib = self.ib
                        for k in range(len(KP)):
                            ib[KP[k]] += KV2[k]
        self.ko = prev_ko
        self.last = prev_last
        self.zob = prev_zob

    def _libs(self, idx, color):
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

    def group(self, idx):
        b = self.b
        color = b[idx]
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
        return len(self.group(idx)[1])

    def is_legal(self, idx, color):
        rec = self.make(idx, color)
        if rec is None:
            return False
        self.unmake(rec)
        return True

    def area(self):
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


# ---------------------------------------------------------------- 征子读取
class LadderCache:
    def __init__(self, cap=40000):
        self.d = {}
        self.cap = cap

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        if len(self.d) >= self.cap:
            self.d.clear()
        self.d[k] = v


LCACHE = LadderCache()


def _light_copy(pos):
    """不带 history 的轻量复制（征子读取用）。"""
    p = Pos.__new__(Pos)
    p.b = pos.b[:]
    p.ib = None
    p.iw = None
    p.ko = -1
    p.hist = ()
    p.last = pos.last
    p.nstones = pos.nstones
    p.zob = pos.zob
    p.mark = [0] * NPAD
    p.lmark = [0] * NPAD
    p.stamp = 0
    return p


def ladder_dead(pos, anchor, budget=120):
    """判断 anchor 所在棋块是否征子被吃。

    标准读法：攻方打吃 → 守方被逼单点延伸 → 反复，直到守方气数≥3（逃出）
    或气数=1（被提）。攻方两种打吃方向都试，任一成功即判死。
    """
    b = pos.b
    color = b[anchor]
    if color == EMPTY:
        return False
    grp, libs = pos.group(anchor)
    if len(libs) != 2 or len(grp) > 7:
        return False
    key = (pos.zob, anchor)
    hit = LCACHE.get(key)
    if hit is not None:
        return hit
    opp = 3 - color
    res = False
    for first in libs:
        trial = _light_copy(pos)
        if _ladder_line(trial, anchor, first, opp, color, budget):
            res = True
            break
    LCACHE.put(key, res)
    return res


def _ladder_line(trial, anchor, first_atari, attacker, defender, budget):
    b = trial.b
    rec = trial.make(first_atari, attacker)
    if rec is None:
        return False
    nodes = 1
    grp, libs = trial.group(anchor)
    if len(libs) >= 3:
        return False
    if len(libs) <= 1:
        return True
    while nodes < budget:
        # 守方被逼只能从唯一一口气延伸
        if len(libs) != 1:
            return False
        esc = libs[0]
        r2 = trial.make(esc, defender)
        if r2 is None:
            return True
        nodes += 1
        grp, libs = trial.group(anchor)
        if not grp:
            return True
        if len(libs) >= 3:
            return False
        if len(libs) == 0:
            return True
        if len(libs) == 1:
            # 守方自紧气/被提
            return True
        # 攻方打吃：试两口气，选能继续的那个
        progressed = False
        for lib in libs:
            r3 = trial.make(lib, attacker)
            nodes += 1
            if r3 is None:
                continue
            g2, l2 = trial.group(anchor)
            if not g2:
                trial.unmake(r3)
                return True
            if len(l2) >= 3:
                trial.unmake(r3)
                continue
            if len(l2) == 1:
                trial.unmake(r3)
                return True
            # 检查守方是否还能从这里逃
            ok = True
            for lib2 in l2:
                r4 = trial.make(lib2, defender)
                if r4 is None:
                    continue
                g3, l3 = trial.group(anchor)
                nl3 = len(l3)
                trial.unmake(r4)
                if nl3 >= 3:
                    ok = False
                    break
            if not ok:
                trial.unmake(r3)
                continue
            grp, libs = trial.group(anchor)
            progressed = True
            break
        if not progressed:
            return True
    return False


# ---------------------------------------------------------------- 评估
class Weights:
    """可调权重（供调参/自对弈爬山用）。"""
    influence_T = 1.9
    ladder = 6.0
    atari_pen = 1.6
    libs2_pen = 0.55
    eye_bonus = 0.35
    alive_bonus = 0.8
    dead_pen = 9.0
    capture = 0.0            # 提子已体现在面积里
    tempo = 0.9
    knife = 7.5              # 一把飞刀的基准价值（点）
    knife_hot = 5.0          # 战斗激烈时额外增值
    ko_bonus = 0.6
    edge_pen = 0.05


W = Weights()


def _groups_all(b):
    """一次扫盘，返回 [(color, stones, nlibs)]，按棋盘顺序。

    `evaluate` 原来对每个棋子调 `pos.group(i)`（每次都是一次 BFS +
    两个 stamp 数组），一块 n 子的棋被 BFS 了 n 次。cProfile 里
    `group` 被调 72779 次 = 0.20 s（单点最大累积开销之一）。
    这里改成一次标记 BFS：每块只走一遍，结果与 `pos.group` 同义
    （stones 列表、去重后的气点个数），只是把「气点列表」换成「个数」
    ——`evaluate` 只用 `len(libs)`，`ladder_dead` 需要具体气点时再单独调。
    """
    out = []
    seen = 0
    for i in POINTS:
        color = b[i]
        if color == EMPTY or (seen >> i) & 1:
            continue
        stack = [i]
        seen |= 1 << i
        grp = []
        libs = 0
        while stack:
            p = stack.pop()
            grp.append(p)
            for q in NEI[p]:
                v = b[q]
                if v == EMPTY:
                    libs |= 1 << q
                elif v == color and not (seen >> q) & 1:
                    seen |= 1 << q
                    stack.append(q)
        out.append((color, grp, libs.bit_count()))
    return out


def evaluate(pos, to_move, komi, knives_left, pending_second, hot=0.0,
             knife_w=None, knife_hot=None):
    """从 to_move 视角返回局面分（正=好）。

    knife_w / knife_hot 允许按 agent 覆盖飞刀估值：标定实验说中位数是
    1 目，而默认 7.5 高估 7 倍，需要能做“同一进程内两种估值对打”的实验。
    """
    b = pos.b
    ib = pos.ib
    iw = pos.iw
    sig = _sig
    area_b = 0.0
    for i in POINTS:
        area_b += sig(ib[i] - iw[i])
    # 己方/对方实子修正：势场对小盘面偏软，用真实子数锚定
    nb = 0
    nw = 0
    for i in POINTS:
        v = b[i]
        if v == BLACK:
            nb += 1
        elif v == WHITE:
            nw += 1
    # 影响势 -> 目数：标定实验（16 局自对弈 / 272 个局面 / 最小二乘）得到
    #   final = 0.16*D + 0.26*S - 1.75,  D = 2*area_b-81, S = nb-nw
    # 旧版 0.62*D+0.38*S 的阶段偏差达 +2.3/+4.4/+7.0 目（中盘系统性高估），
    # 新版降到 -1.0/-0.1/+1.1，MAE 9.16 -> 5.38。
    d_area = 2.0 * area_b - AREA
    score_b = (0.16 * d_area + 0.26 * (nb - nw)
               - 1.75 - (komi - 6.5))

    # ---- 棋块安全 ----
    pen_b = 0.0
    pen_w = 0.0
    for color, grp, nl in _groups_all(b):
        v = color
        n = len(grp)
        eyes = 0
        for p in grp:
            for q in NEI[p]:
                if b[q] == EMPTY:
                    ok = True
                    for r in NEI[q]:
                        if b[r] != v and b[r] != 3:
                            ok = False
                            break
                    if ok:
                        eyes += 1
        pen = 0.0
        if nl == 0:
            pen = W.dead_pen * n
        elif nl == 1:
            pen = W.atari_pen * n
        elif nl == 2:
            pen = W.libs2_pen * n
            if eyes == 0 and n <= 6 and ladder_dead(pos, grp[0]):
                pen = W.dead_pen * n
        if eyes >= 2:
            pen -= W.eye_bonus * n
        elif eyes == 1 and nl >= 3:
            pen -= W.eye_bonus * 0.4 * n
        if v == BLACK:
            pen_b += pen
        else:
            pen_w += pen
    score_b -= pen_b
    score_b += pen_w

    # ---- 飞刀储备 ----
    if knives_left:
        kb = knives_left.get(BLACK, 0) if hasattr(knives_left, 'get') else knives_left[0]
        kw = knives_left.get(WHITE, 0) if hasattr(knives_left, 'get') else knives_left[1]
        kv = (W.knife if knife_w is None else knife_w) + \
            (W.knife_hot if knife_hot is None else knife_hot) * min(1.0, hot)
        score_b += kv * (kb - kw)

    # ---- 先手 / 打劫 ----
    tempo = W.tempo
    if pending_second:
        tempo += W.tempo * 0.6
    if to_move == BLACK:
        score_b += tempo
    else:
        score_b -= tempo

    return score_b if to_move == BLACK else -score_b
