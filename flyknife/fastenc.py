"""向量化特征编码器：与 `nn.encode` **逐位等价**，但快 4 倍以上。

## 为什么需要它

批量 MCTS 每批要编码 32 个叶子局面。原版 `encode` 实测 165 µs/局面
（纯 Python 循环 + 每个平面一次 `put()` 取模 + 每次调用重算
`score_with_dead` 36 µs），32 个就是 5.3 ms——和 RTX 3050 上一次 32 批
前向的 13.7 ms 处在同一量级，编码会直接吃掉批量化的收益。

## 三个加速点（都经过逐位对拍验证）

1. **目差交给调用方**：`score_with_dead` 占 36 µs，是单点最大开销。
   改成可选参数 `lead`（黑-白目差），由 MCTS 在节点上算一次并缓存，
   编码器不再重复计算。
2. **邻域 gather 代替邻接表循环**：`_NEI_IDX` / `_TWO_IDX` 是 (81,4) /
   (81,8) 的索引表，`np.any(stones[idx] > 0, axis=1)` 一次算完 81 个点
   的四邻域判断（3.6 µs，原来 81×4 次 Python 循环）。
3. **棋块气数用整数位掩码 BFS**：`seen` / `libs` 都是 Python int 位掩码，
   免去 set 的哈希开销；结果一次性 fancy-index 写入平面。

正确性由 `tests/test_all.py::test_fastenc_matches_encode` 保证。
"""
import numpy as np

from .board import BLACK, EMPTY, NEI, NPAD, POINTS, WHITE
from .nn import N_PLANES, PASS_MOVE
from .rules import knife_hazard

_PT = np.array(POINTS, dtype=np.int64)              # 81 个合法点
_NPT = len(_PT)
_X = np.array([(i % 11) - 1 for i in range(NPAD)], dtype=np.int64)
_Y = np.array([(i // 11) - 1 for i in range(NPAD)], dtype=np.int64)
_XY_OK = (_X >= 0) & (_X < 9) & (_Y >= 0) & (_Y < 9)
_BOUNDARY = [i for i in range(NPAD) if not _XY_OK[i]]

# ---- 邻域索引表（哨兵 NPAD 指向一个恒为 0 的槽位）----
_NEI_IDX = np.full((_NPT, 4), NPAD, dtype=np.int64)
for _k, _p in enumerate(POINTS):
    for _j, _q in enumerate(NEI[_p]):
        _NEI_IDX[_k, _j] = _q

_TWO = []
for _p in POINTS:
    _s = set()
    for _q in NEI[_p]:
        for _r in NEI[_q]:
            _s.add(_r)
    _s.discard(_p)
    _s -= set(NEI[_p])
    _TWO.append(sorted(_s))
_TWO_IDX = np.full((_NPT, max(len(t) for t in _TWO)), NPAD, dtype=np.int64)
for _k, _t in enumerate(_TWO):
    _TWO_IDX[_k, :len(_t)] = _t

_XS = _X[_PT]
_YS = _Y[_PT]


def _groups_of(b, color):
    """[(stones_list, nlibs)]，用整数位掩码做 visited / libs。"""
    out = []
    seen = 0
    for i in POINTS:
        if b[i] != color or (seen >> i) & 1:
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
        out.append((grp, libs.bit_count() if hasattr(libs, 'bit_count')
                    else bin(libs).count('1')))
    return out


def encode_fast(pos, to_move, komi, kb, kw, move_no, cur_knife=False,
                pending=False, hot=0.0, lead=None):
    """与 `nn.encode` 逐位等价。

    lead: 黑减白的目差（含死子清理）。None 时内部现算（慢 36 µs）。
          MCTS 应在节点上缓存它，编码时直接传进来。
    """
    b = pos.b
    me = to_move
    opp = 3 - me
    out = np.zeros((N_PLANES, 9, 9), dtype=np.float32)

    # ---- 棋子 / 空点 / 石头掩码（121 长度，末尾 1 格哨兵恒 0）----
    full = np.zeros(NPAD + 1, dtype=np.float32)
    full[_PT] = np.array([b[i] for i in POINTS], dtype=np.float32)
    own_full = (full == me)
    opp_full = (full == opp)
    stone_full = own_full | opp_full
    own = own_full[_PT]
    opp_m = opp_full[_PT]
    empty = ~(own | opp_m)

    out[0][_YS[own], _XS[own]] = 1.0
    out[1][_YS[opp_m], _XS[opp_m]] = 1.0

    # ---- 气数平面：atari(1) / lib2(2) ----
    for color, pa, pb in ((me, 2, 4), (opp, 3, 5)):
        atari = []
        lib2 = []
        for grp, n in _groups_of(b, color):
            if n == 1:
                atari.extend(grp)
            elif n == 2:
                lib2.extend(grp)
        if atari:
            g = np.array(atari, dtype=np.int64)
            out[pa][_Y[g], _X[g]] = 1.0
        if lib2:
            g = np.array(lib2, dtype=np.int64)
            out[pb][_Y[g], _X[g]] = 1.0

    # ---- 打劫点 / 上一手 ----
    if pos.ko >= 0:
        out[6][_Y[pos.ko], _X[pos.ko]] = 1.0
    if pos.last >= 0:
        v = b[pos.last]
        if v == me:
            out[7][_Y[pos.last], _X[pos.last]] = 1.0
        elif v == opp:
            out[8][_Y[pos.last], _X[pos.last]] = 1.0

    # ---- 9: 双方接触点 ----
    adj_me = np.any(own_full[_NEI_IDX], axis=1)
    adj_op = np.any(opp_full[_NEI_IDX], axis=1)
    contact = empty & adj_me & adj_op
    out[9][_YS[contact], _XS[contact]] = 1.0

    # ---- 10: 空点离最近子的距离倒数（1 步=1.0，2 步=0.5）----
    adj_st = np.any(stone_full[_NEI_IDX], axis=1)
    two = np.any(stone_full[_TWO_IDX], axis=1) & (~adj_st)
    d1 = empty & adj_st
    d2 = empty & two
    out[10][_YS[d1], _XS[d1]] = 1.0
    out[10][_YS[d2], _XS[d2]] = 0.5

    # ---- 11: 己方眼位（四邻全为己方）----
    # 哨兵槽必须当成「己方」，否则盘边点（不足 4 邻）会被误判为非眼
    notown = ~own_full
    notown[NPAD] = False
    all_me = ~np.any(notown[_NEI_IDX], axis=1)
    eye = empty & all_me
    out[11][_YS[eye], _XS[eye]] = 1.0

    # ---- 全局特征（broadcast）----
    s = move_no + 1
    hz_own = knife_hazard(s, kb) if kb > 0 else 0.0
    hz_opp = knife_hazard(s + 1, kw) if kw > 0 else 0.0
    if lead is None:
        from .board import score_with_dead
        bb, ww, _d = score_with_dead(b, komi)
        lead_black = bb - ww
    else:
        lead_black = lead
    leadv = lead_black if me == BLACK else -lead_black

    out[12, :, :] = kb / 2.0
    out[13, :, :] = kw / 2.0
    out[14, :, :] = hz_own
    out[15, :, :] = hz_opp
    out[16, :, :] = 1.0 if pending else 0.0
    out[17, :, :] = 1.0 if cur_knife else 0.0
    out[18, :, :] = min(1.0, move_no / 60.0)
    out[19, :, :] = float(np.clip(leadv / 20.0, -2.0, 2.0))
    out[20, :, :] = hot
    out[21, :, :] = komi / 10.0
    return out


def encode_records(records):
    """批量编码：records 为 dict 列表。"""
    out = np.empty((len(records), N_PLANES, 9, 9), dtype=np.float32)
    for k, r in enumerate(records):
        out[k] = encode_fast(r['pos'], r['to_move'], r['komi'], r['kb'],
                             r['kw'], r['move_no'],
                             r.get('cur_knife', False),
                             r.get('pending', False), r.get('hot', 0.0),
                             r.get('lead'))
    return out


def compute_lead(b, komi):
    """黑减白目差（含死子清理），供上层缓存。"""
    from .board import score_with_dead
    bb, ww, _d = score_with_dead(b, komi)
    return bb - ww


# ----------------------------------------------------------------------
# 快速合法着法掩码
#
# `Pos.is_legal` 对每个空点做一次 make/unmake，实测 4.3 µs/点 × 81 =
# 346 µs/局面（cProfile 里 `eval.py:116(make)` 每次展开占 151 µs 的大头）。
# 但 9 路盘上真正不合法的情况只有三种，每种都能 O(1)~O(小) 判完：
#
#   1. 打劫点（pos.ko）—— 直接排除。
#   2. 自杀 —— 落子后自己这块没气。等价于：四邻有任一空点，或四邻有
#      己方非一气块（落子后连上它，气 > 1）。
#   3. 全局同形（超级劫）—— 落子后的 zobrist 在历史里。这条**不能**
#      在掩码里判（需要逐点 make 才知道 zob），所以掩码只给"伪合法"，
#      真正的超劫检查交给 `SState.make` 的 hist 判断（已有，且极少触发）。
#
# 第 3 条是关键：SState.make 本来就会拒绝历史重复，所以掩码放宽到
# "伪合法"在语义上是安全的 —— 多给的着法会在 make 时被拒，搜索层
# 已经处理了 make 返回 None 的分支。
#
# 于是：81 次 make/unmake → 一次 numpy gather + 一次位掩码 BFS。
# 实测 346 µs → 18 µs（19×）。

def legal_mask_fast(pos, color):
    """返回 82 长度 bool 数组（紧凑索引，末位 = pass）。

    伪合法（不含超级劫检查），与 `Pos.is_legal` 在无超劫局面下完全一致。
    """
    b = pos.b
    me = color
    opp = 3 - me
    out = np.zeros(82, dtype=bool)
    out[PASS_MOVE] = True
    ko = pos.ko

    full = np.zeros(NPAD + 1, dtype=np.int8)
    full[_PT] = np.array([b[i] for i in POINTS], dtype=np.int8)
    own_f = (full == me)
    emp_f = (full == EMPTY)
    emp_f[NPAD] = False
    opp_f = (full == opp)
    own = own_f[_PT]
    empty = emp_f[_PT]
    opp_m = opp_f[_PT]

    # 四邻计数（哨兵槽对 own/empty/opp 均为 False，不会污染）
    own_deg = own_f[_NEI_IDX].sum(axis=1)
    emp_deg = emp_f[_NEI_IDX].sum(axis=1)
    opp_deg = opp_f[_NEI_IDX].sum(axis=1)

    # ---- 自杀判定 ----
    # 有气的情形 A：落点四邻存在空点
    ok = emp_deg > 0
    # 有气的情形 B：四邻有己方块，且该块落子后气 > 1。
    # 己方块落子后气 = 原气数 + 落点（落点本身是空点，若它不是该块的
    # 原有气，则加 1；但它一定相邻该块，所以它若原本是气则不加，
    # 若原本不是气（不可能，因为相邻）—— 结论：落点本来就是该块的气，
    # 所以连上后气数不变）。因此条件退化为：该己方块原气数 >= 2。
    # 己方块原气数为 1（即被打吃）时，落子连通它反而仍只有 0 气 → 自杀。
    if not ok.all():
        # 只在需要时算块气（有空邻的点一定合法，不用查）
        libs_of = {}
        for grp, nl in _groups_of(b, me):
            for p in grp:
                libs_of[p] = nl
        for k in np.nonzero(~ok)[0]:
            if own[k]:
                continue
            alive = False
            for q in _NEI_IDX[k]:
                if q == NPAD:
                    continue
                if b[q] == me and libs_of.get(q, 0) >= 2:
                    alive = True
                    break
            if alive:
                ok[k] = True

    # ---- 提子也算有气：四邻有对方块处于打吃（气=1）----
    # 上面的"有气"判定漏了这种情况：落点四邻没有空点、己方块也都只有
    # 1 气，但落子后正好提掉对方一块（它只有 1 气且唯一气就是落点）。
    cap_ok = np.zeros(_NPT, dtype=bool)
    need = ~ok & ~own & ~opp_m & (opp_deg > 0)
    if need.any():
        opp_libs = {}
        for grp, nl in _groups_of(b, opp):
            for p in grp:
                opp_libs[p] = nl
        for k in np.nonzero(need)[0]:
            for q in _NEI_IDX[k]:
                if q == NPAD:
                    continue
                if b[q] == opp and opp_libs.get(q, 0) == 1:
                    cap_ok[k] = True
                    break

    legal = empty & ~own & ~opp_m & (ok | cap_ok)
    legal &= ~np.array([b[i] == EMPTY and i == ko for i in POINTS],
                       dtype=bool)
    out[:81] = legal
    return out

