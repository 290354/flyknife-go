"""着手生成与先验（policy prior）。

先验 = 3x3 八邻域模式表（可由自对弈统计训练） x 手工战术特征。
模式表思想来自 Pachi 的 pattern 特征与 KataGo 的 policy head；
这里用纯 Python 的 6561 项表实现，训练时做计数平滑。

战术特征（9 路盘上决定性很强）：
  * 提子 / 逃出打吃 / 双打吃
  * 自紧气（self-atari）惩罚
  * 填自己真眼惩罚
  * 一线/二线惩罚（随阶段衰减）
  * 与上一手的距离、与"争夺区"的距离

性能：整盘棋块信息（gid/size/libs）一次扫描算好复用，
单点自紧气用轻量 flood fill（不动影响势），整盘候选生成约 0.4ms。
"""
import random

from .board import BLACK, CHEB, DIAG, EMPTY, NEI, NPAD, POINTS, WHITE, XY
from .eval import Pos, pattern_code

PAT_SIZE = 6561
ORTH = (1, 3, 4, 6)     # DIRS8 中正交方向的索引

_GID = [0] * NPAD
_GSZ = [0] * NPAD
_GLB = [0] * NPAD
_GMARK = [0] * NPAD
_LMARK = [0] * NPAD
_ST = [0]


def _decode(code):
    d = []
    for _ in range(8):
        d.append(code % 3)
        code //= 3
    return d


_PAT_CACHE = None


def _init_pattern_table():
    """用形状启发式初始化模式权重（之后可由自对弈统计覆盖）。

    结果模块级缓存：6561×3 项的构造要 15 ms，而每局棋都会新建
    Policy（`Agent.__init__` → `Policy(seed)`），不缓存就是纯浪费。
    表本身在训练时是拷贝后覆盖的，共享只读默认值安全。
    """
    global _PAT_CACHE
    if _PAT_CACHE is not None:
        return [list(row) for row in _PAT_CACHE]
    w = [[0.0] * PAT_SIZE for _ in range(3)]
    for code in range(PAT_SIZE):
        d = _decode(code)
        own_o = sum(1 for i in ORTH if d[i] == 1)
        opp_o = sum(1 for i in ORTH if d[i] == 2)
        own_d = sum(1 for i in range(8) if i not in ORTH and d[i] == 1)
        opp_d = sum(1 for i in range(8) if i not in ORTH and d[i] == 2)
        v = 1.0 + 0.60 * own_o + 0.22 * own_d - 0.30 * opp_o - 0.10 * opp_d
        if opp_o == 4:
            v *= 0.30
        if own_o == 4:
            v *= 0.04          # 自己真眼/单官
        if own_o + opp_o == 4 and own_o >= 1 and opp_o >= 1:
            v *= 1.25          # 贴身缠斗点
        if own_o == 0 and opp_o == 0 and own_d == 0 and opp_d == 0:
            v = 0.85           # 空旷点
        if v < 0.02:
            v = 0.02
        w[BLACK][code] = v
        w[WHITE][code] = v
    _PAT_CACHE = [list(row) for row in w]
    return w


def group_map(b):
    """一次扫描算出全盘棋块信息：每点 -> 组号/组大小/气数。"""
    _ST[0] += 1
    st = _ST[0]
    gm = _GMARK
    lm = _LMARK
    gid = _GID
    gsz = _GSZ
    glb = _GLB
    ng = 0
    for i in POINTS:
        if b[i] == EMPTY or gm[i] == st:
            continue
        color = b[i]
        grp = [i]
        gm[i] = st
        libs = 0
        k = 0
        while k < len(grp):
            p = grp[k]
            k += 1
            for q in NEI[p]:
                v = b[q]
                if v == EMPTY:
                    if lm[q] != st:
                        lm[q] = st
                        libs += 1
                elif v == color and gm[q] != st:
                    gm[q] = st
                    grp.append(q)
        n = len(grp)
        for p in grp:
            gid[p] = ng
            gsz[p] = n
            glb[p] = libs
        ng += 1
    return ng


def group_libs_of(b, idx):
    """单点所在块的气数（轻量 flood fill，不碰影响势）。"""
    color = b[idx]
    if color == EMPTY:
        return 0
    _ST[0] += 1
    st = _ST[0]
    gm = _GMARK
    lm = _LMARK
    grp = [idx]
    gm[idx] = st
    libs = 0
    k = 0
    while k < len(grp):
        p = grp[k]
        k += 1
        for q in NEI[p]:
            v = b[q]
            if v == EMPTY:
                if lm[q] != st:
                    lm[q] = st
                    libs += 1
            elif v == color and gm[q] != st:
                gm[q] = st
                grp.append(q)
    return libs


def libs_after_play(b, idx, color):
    """假设在 idx 落 color 一子，返回该子所在块的气数（含提子）。

    只用于判定“是否自紧气”，所以一旦气数 ≥ 2 就提前退出（快 3-5 倍）。
    """
    opp = 3 - color
    for n in NEI[idx]:
        if b[n] == opp and group_libs_of(b, n) == 1:
            return 99          # 提子，不是自紧气
    b[idx] = color
    _ST[0] += 1
    st = _ST[0]
    gm = _GMARK
    lm = _LMARK
    grp = [idx]
    gm[idx] = st
    libs = 0
    k = 0
    while k < len(grp):
        p = grp[k]
        k += 1
        for q in NEI[p]:
            v = b[q]
            if v == EMPTY:
                if lm[q] != st:
                    lm[q] = st
                    libs += 1
                    if libs >= 2:
                        b[idx] = EMPTY
                        return 2
            elif v == color and gm[q] != st:
                gm[q] = st
                grp.append(q)
    b[idx] = EMPTY
    return libs


def atari_risk(b, idx, color, glb):
    """快速判定 idx 落子是否自紧气（气≤1）。多数点直接排除，不跑 flood fill。"""
    empty_n = 0
    tight = False
    for n in NEI[idx]:
        v = b[n]
        if v == EMPTY:
            empty_n += 1
        elif v == color and glb[n] <= 2:
            tight = True
    if empty_n >= 2 and not tight:
        return False
    return libs_after_play(b, idx, color) <= 1


class Policy:
    def __init__(self, seed=None):
        self.w = _init_pattern_table()
        self.cnt = [[0] * PAT_SIZE for _ in range(3)]
        self.rng = random.Random(seed)

    # ---------------- 模式表训练 ----------------
    def train_count(self, color, code, weight=1.0):
        self.cnt[color][code] += weight

    def save(self, path):
        """把模式表写成 JSON（便于 diff / 人工审阅，不用 pickle）。"""
        import json
        data = {'version': 1,
                'black': list(self.w[BLACK]),
                'white': list(self.w[WHITE])}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        return path

    def load(self, path):
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for c, key in ((BLACK, 'black'), (WHITE, 'white')):
            arr = data.get(key)
            if arr and len(arr) == PAT_SIZE:
                self.w[c] = [float(v) for v in arr]
        return self

    def flush_training(self, alpha=80.0, gain=1.0, lo=0.01, hi=50.0):
        """把累计的访问计数转成模式权重更新。

        更新式（相对频次的幂次修正）：
            ratio = (n / total) / (1 / PAT_SIZE)     观测频次 vs 均匀预期
            w    = w * ratio ** (total / (total + alpha))

        为什么不是简单平均：
          旧版 `w = (w*alpha + n) / (alpha + 6n)` 的分母随计数增长，
          会把**被访问最多**的模式权重压低（实测 1.0 -> 0.18），
          与“多访问 = 好棋”的训练目标正好相反。
        新版只对“高于均匀预期”的模式加权，未被访问的模式原封不动，
          且指数 `total/(total+alpha)` 让样本越多、修正越充分（贝叶斯收缩）。
        这正是 KataGo 用交叉熵拟合访问分布的离散化版本：
          学的是“相对先验的概率比”，不是绝对计数。
        """
        for c in (BLACK, WHITE):
            base = self.w[c]
            cnt = self.cnt[c]
            total = 0.0
            for code in range(PAT_SIZE):
                total += cnt[code]
            if total <= 0:
                continue
            expo = total / (total + alpha)
            uniform = 1.0 / PAT_SIZE
            for code in range(PAT_SIZE):
                n = cnt[code]
                if n <= 0:
                    continue          # 未访问：保持先验不动
                ratio = (n / total) / uniform
                if ratio <= 0:
                    continue
                mult = ratio ** expo
                mult = min(5.0, max(0.2, mult))
                v = base[code] * mult * gain
                base[code] = min(hi, max(lo, v))
                cnt[code] = 0

    # ---------------- 候选点 ----------------
    def candidates(self, st, topk=56, opp_knife_p=0.0, robust=0.0):
        pos = st.pos
        b = pos.b
        color = st.to_move
        opp = 3 - color
        last = pos.last
        w = self.w[color]
        ib = pos.ib
        iw = pos.iw
        move_no = st.move_no
        stage = min(1.0, move_no / 60.0)
        own_side = ib if color == BLACK else iw
        opp_side = iw if color == BLACK else ib

        group_map(b)
        gid = _GID
        gsz = _GSZ
        glb = _GLB

        out = []
        for i in POINTS:
            if b[i] != EMPTY:
                continue
            code = pattern_code(b, i, color)
            mult = w[code]
            cap = 0
            own_atari = 0
            opp_atari = 0
            seen_g = None
            own_groups = None
            for n in NEI[i]:
                v = b[n]
                if v == opp:
                    if glb[n] == 1:
                        g = gid[n]
                        if seen_g is None:
                            seen_g = set()
                        if g not in seen_g:
                            seen_g.add(g)
                            cap += gsz[n]
                            opp_atari += 1
                elif v == color:
                    if glb[n] == 1:
                        own_atari = 1
            if cap:
                mult *= 1.0 + 1.1 * cap
            elif own_atari:
                mult *= 1.35
            if opp_atari >= 2:
                mult *= 1.5
            # 自紧气（快速预筛：空旷点直接跳过）
            if not cap and atari_risk(b, i, color, glb):
                mult *= 0.04
            # 填自己真眼
            if _is_own_eye(b, i, color):
                mult *= 0.01
            x, y = XY[i]
            e = min(x, y, 8 - x, 8 - y)
            if e == 0:
                mult *= 0.55 / (1.0 + 0.9 * stage)
            elif e == 1 and move_no < 25:
                mult *= 0.80
            if last >= 0:
                d = CHEB[i * NPAD + last]
                if d <= 2:
                    mult *= 1.30
                elif d <= 4:
                    mult *= 1.12
            diff = own_side[i] - opp_side[i]
            if -1.2 < diff < 1.2:
                mult *= 1.18
            elif diff > 4.0:
                mult *= 0.85
            # 稳健性修正（飞刀窗口内避开薄手）
            if robust > 0 and opp_knife_p > 0:
                thin = 0.0
                for n in NEI[i]:
                    v = b[n]
                    if v == color:
                        if glb[n] <= 1:
                            thin = 1.0
                            break
                        if glb[n] == 2 and thin < 0.45:
                            thin = 0.45
                if thin < 1.0 and atari_risk(b, i, color, glb):
                    thin = 1.0
                if thin > 0:
                    mult *= max(0.3, 1.0 - robust * 0.6 * opp_knife_p * thin)
            out.append((mult, i))
        out.sort(reverse=True)
        if len(out) > topk:
            out = out[:topk]
        tot = 0.0
        for s, _ in out:
            tot += s
        if tot <= 0:
            n = max(1, len(out))
            return [(1.0 / n, i) for _, i in out]
        return [(s / tot, i) for s, i in out]

    def prior_of(self, st, idx):
        for p, i in self.candidates(st, topk=400):
            if i == idx:
                return p
        return 0.0


def _is_own_eye(b, idx, color):
    for n in NEI[idx]:
        v = b[n]
        if v != color and v != 3:
            return False
    for n in DIAG[idx]:
        if b[n] == 3 - color:
            return False
    return True
