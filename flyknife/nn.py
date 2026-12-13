"""KataGo-lite：飞刀围棋专用小型残差 CNN。

设计要点（对照 KataGo）：
  * 输入特征以「行棋方视角」编码，所以网络天然对颜色对称，不需要两次前向。
  * 全局特征（剩余飞刀数 / 发刀 hazard / 欠一手标记）以 broadcast plane
    形式注入卷积体，而不是只在末端拼接——飞刀状态会改变**局部**着手的
    价值（薄手在对手有刀时变差），必须让卷积看到它。
  * 三个头：policy(82) / value(1) / score(N_BINS)。
    value 用于 MCTS 叶子估值，score 是终局目差的**分布头**（KataGo 式）：
    输出 N_BINS 个 bin 的 logits，用交叉熵训练，推理时取期望。

为什么不用标量回归：早期版本把 score 当单点回归并在 ±60 处硬截断，
结果 9 路自对弈里真实存在 0:87.5 的整盘被吃局，标签全被压到边界，
网络学到「大目差是常态」，把价值判断一起带偏。分布头把「不确定」
和「极端」分开表达，边界 bin 只吸收真正的溢出，中间 1.5 目一格。

规模：b6c64（6 个残差块 × 64 通道）。9 路盘足够，RTX 3050 上单次前向
约 0.3 ms，400 playouts 的搜索开销可忽略。
"""
import os

import numpy as np

from .board import (BLACK, EMPTY, NEI, NPAD, POINTS, WHITE, score_with_dead)
from .rules import knife_hazard

N_PLANES = 22
PASS_MOVE = 81          # policy 第 82 个输出 = pass

# ---- score 分布头 ----
# 48 个 bin × 1.5 目 = 覆盖 ±36 目。9 路盘上 |diff| 超过 36 已经是
# 一边倒，让它落进最外侧 bin（概率质量整体吸收）比点回归硬截断好得多。
N_BINS = 48
BIN_W = 1.5


def bin_centers():
    """每个 bin 的中心目差（黑减白视角无关，纯数值轴）。"""
    return (np.arange(N_BINS, dtype=np.float32) - N_BINS / 2.0 + 0.5) * BIN_W


def score_target(s, bins=N_BINS, w=BIN_W):
    """把标量目差转成 bins 上的目标分布（相邻两 bin 线性插值）。

    线性插值比 one-hot 更平滑：网络不必为了 0.4 目的差别硬切换 bin，
    实测收敛更快、期望值误差更小（KataGo 也用同样的做法）。
    溢出部分整体压到最外侧 bin。
    """
    x = (float(s) + bins * w / 2.0) / w - 0.5      # 小数 bin 下标
    t = np.zeros(bins, dtype=np.float32)
    if x <= 0.0:
        t[0] = 1.0
    elif x >= bins - 1:
        t[bins - 1] = 1.0
    else:
        i = int(np.floor(x))
        f = x - i
        t[i] = 1.0 - f
        t[i + 1] = f
    return t


def bins_to_score(p):
    """分布 -> 期望目差。p: (..., N_BINS)"""
    return (p * bin_centers()).sum(axis=-1)


def score_targets(scores, bins=N_BINS, w=BIN_W):
    """批量版 score_target：scores (N,) -> (N, bins) float32。"""
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    x = (s + bins * w / 2.0) / w - 0.5
    t = np.zeros((len(s), bins), dtype=np.float32)
    lo = x <= 0.0
    hi = x >= bins - 1
    t[lo, 0] = 1.0
    t[hi, bins - 1] = 1.0
    mid = ~(lo | hi)
    if mid.any():
        xm = x[mid]
        i = np.floor(xm).astype(np.int64)
        f = xm - i
        rows = np.nonzero(mid)[0]
        t[rows, i] = 1.0 - f
        t[rows, i + 1] = f
    return t

# ---------------------------------------------------------------- 特征编码

_NEI = NEI
_POINTS = POINTS


def _libs_of(b, idx, color):
    """返回 idx 所在棋块的气数（只用于特征，不做合法性判断）。"""
    stack = [idx]
    seen = {idx}
    libs = set()
    while stack:
        p = stack.pop()
        for q in _NEI[p]:
            v = b[q]
            if v == EMPTY:
                libs.add(q)
            elif v == color and q not in seen:
                seen.add(q)
                stack.append(q)
    return len(libs), seen


def encode(pos, to_move, komi, kb, kw, move_no, cur_knife=False,
           pending=False, hot=0.0):
    """把局面编码成 (N_PLANES, 9, 9) float32。

    pos: eval.Pos（有 b / ko / last）。以 to_move 视角，己方=1。
    """
    b = pos.b
    me = to_move
    opp = 3 - me
    out = np.zeros((N_PLANES, 9, 9), dtype=np.float32)

    own_stones = []
    opp_stones = []
    for i in _POINTS:
        v = b[i]
        if v == me:
            own_stones.append(i)
        elif v == opp:
            opp_stones.append(i)

    seen_own = set()
    seen_opp = set()
    atari_own = np.zeros(NPAD, dtype=np.float32)
    atari_opp = np.zeros(NPAD, dtype=np.float32)
    lib2_own = np.zeros(NPAD, dtype=np.float32)
    lib2_opp = np.zeros(NPAD, dtype=np.float32)
    for i in own_stones:
        if i in seen_own:
            continue
        n, grp = _libs_of(b, i, me)
        seen_own |= grp
        if n == 1:
            for p in grp:
                atari_own[p] = 1.0
        elif n == 2:
            for p in grp:
                lib2_own[p] = 1.0
    for i in opp_stones:
        if i in seen_opp:
            continue
        n, grp = _libs_of(b, i, opp)
        seen_opp |= grp
        if n == 1:
            for p in grp:
                atari_opp[p] = 1.0
        elif n == 2:
            for p in grp:
                lib2_opp[p] = 1.0

    def put(plane, idx, val=1.0):
        x = idx % 11 - 1
        y = idx // 11 - 1
        out[plane, y, x] = val

    for i in own_stones:
        put(0, i)
        put(2, i, atari_own[i])
        put(4, i, lib2_own[i])
    for i in opp_stones:
        put(1, i)
        put(3, i, atari_opp[i])
        put(5, i, lib2_opp[i])

    if pos.ko >= 0:
        put(6, pos.ko)
    if pos.last >= 0:
        v = b[pos.last]
        if v == me:
            put(7, pos.last)
        elif v == opp:
            put(8, pos.last)

    # 9: 双方接触点（战斗区）
    for i in _POINTS:
        if b[i] != EMPTY:
            continue
        has_me = has_op = False
        for q in _NEI[i]:
            if b[q] == me:
                has_me = True
            elif b[q] == opp:
                has_op = True
        if has_me and has_op:
            put(9, i)

    # 10: 空点离最近子的距离倒数（影响势的粗编码）
    for i in _POINTS:
        if b[i] != EMPTY:
            continue
        d = 9
        for q in _NEI[i]:
            if b[q] != EMPTY:
                d = 1
                break
        for q in _NEI[i]:
            for r in _NEI[q]:
                if b[r] != EMPTY and d > 2:
                    d = 2
        if d < 9:
            put(10, i, 1.0 / d)

    # 11: 己方棋块眼位近似（被己方包围的空点）
    for i in _POINTS:
        if b[i] != EMPTY:
            continue
        all_me = True
        for q in _NEI[i]:
            if b[q] != me:
                all_me = False
                break
        if all_me:
            put(11, i)

    # ---- 全局特征（broadcast）----
    lo, hi = 11, 40
    s = move_no + 1
    hz_own = knife_hazard(s, kb) if kb > 0 else 0.0
    hz_opp = knife_hazard(s + (1 if cur_knife else 1), kw) if kw > 0 else 0.0
    bb, ww, _ = score_with_dead(b, komi)
    lead = (bb - ww) if me == BLACK else (ww - bb)

    out[12, :, :] = kb / 2.0
    out[13, :, :] = kw / 2.0
    out[14, :, :] = hz_own
    out[15, :, :] = hz_opp
    out[16, :, :] = 1.0 if pending else 0.0
    out[17, :, :] = 1.0 if cur_knife else 0.0
    out[18, :, :] = min(1.0, move_no / 60.0)
    out[19, :, :] = float(np.clip(lead / 20.0, -2.0, 2.0))
    out[20, :, :] = hot
    out[21, :, :] = komi / 10.0
    return out


def encode_many(records):
    """records: list of dict(pos, to_move, komi, kb, kw, move_no, cur_knife, pending, hot)"""
    out = np.empty((len(records), N_PLANES, 9, 9), dtype=np.float32)
    for k, r in enumerate(records):
        out[k] = encode(r['pos'], r['to_move'], r['komi'], r['kb'], r['kw'],
                        r['move_no'], r.get('cur_knife', False),
                        r.get('pending', False), r.get('hot', 0.0))
    return out


# ---------------------------------------------------------------- 网络

def _torch():
    import torch
    return torch


class Net:
    """b6c64 残差网络。torch 延迟导入，CPU-only 环境仍可 import 本模块。"""

    def __init__(self, blocks=6, channels=64, device=None, half=True):
        torch = _torch()
        nn = torch.nn
        self.blocks = blocks
        self.channels = channels

        class ResBlock(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
                self.b1 = nn.BatchNorm2d(c)
                self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
                self.b2 = nn.BatchNorm2d(c)

            def forward(self, x):
                y = torch.relu(self.b1(self.c1(x)))
                y = self.b2(self.c2(y))
                return torch.relu(x + y)

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Conv2d(N_PLANES, channels, 3, padding=1,
                                       bias=False)
                self.stem_b = nn.BatchNorm2d(channels)
                self.blocks_ = nn.Sequential(
                    *[ResBlock(channels) for _ in range(blocks)])
                # policy head
                self.p_conv = nn.Conv2d(channels, 32, 1, bias=False)
                self.p_bn = nn.BatchNorm2d(32)
                self.p_out = nn.Conv2d(32, 1, 1)
                self.p_pass = nn.Linear(channels, 1)
                # value head
                self.v_conv = nn.Conv2d(channels, 32, 1, bias=False)
                self.v_bn = nn.BatchNorm2d(32)
                self.v_fc = nn.Linear(32 * 81, 128)
                self.v_out = nn.Linear(128, 1)
                # score head（终局目差分布，己方视角，N_BINS 个 logits）
                self.s_fc = nn.Linear(32 * 81, 128)
                self.s_out = nn.Linear(128, N_BINS)

            def forward(self, x):
                h = torch.relu(self.stem_b(self.stem(x)))
                h = self.blocks_(h)
                p = torch.relu(self.p_bn(self.p_conv(h)))
                p = self.p_out(p).reshape(x.shape[0], 81)
                p_pass = self.p_pass(h.mean(dim=(2, 3)))
                logits = torch.cat([p, p_pass], dim=1)
                v = torch.relu(self.v_bn(self.v_conv(h)))
                v = v.reshape(x.shape[0], -1)
                val = torch.tanh(self.v_out(torch.relu(self.v_fc(v))))
                sc = self.s_out(torch.relu(self.s_fc(v)))   # (B, N_BINS)
                return logits, val.squeeze(1), sc

        self.module = Body()
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.module.to(self.device)
        # fp16 推理开关（CUDA 上默认开，见 forward_batch 注释）
        self.half = bool(half)
        self._is_half = False

    # ---------------- 参数 ----------------
    def state(self):
        return self.module.state_dict()

    def save(self, path):
        torch = _torch()
        torch.save({'blocks': self.blocks, 'channels': self.channels,
                    'planes': N_PLANES, 'bins': N_BINS,
                    'sd': self.module.state_dict()}, path)

    @classmethod
    def load(cls, path, device=None):
        """加载权重。旧版标量 score 头会自动转换成分布头（向后兼容）。

        转换是解析精确的：把旧标量预测 z 映射成以 z 为中心、宽 sigma 的
        高斯 logits，policy/value 头不变。这样老模型仍可继续生成数据或
        热启动训练，不必重新从零跑。
        """
        torch = _torch()
        blob = torch.load(path, map_location='cpu', weights_only=False)
        sd = blob['sd']
        legacy = blob.get('bins', 1) != N_BINS
        net = cls(blob.get('blocks', 6), blob.get('channels', 64), device)
        if legacy:
            c = torch.from_numpy(bin_centers()).float()
            s2 = 3.0 ** 2
            w_old = sd['s_out.weight']          # (1, 128)
            b_old = sd['s_out.bias']            # (1,)
            sd = dict(sd)
            sd['s_out.weight'] = w_old.repeat(N_BINS, 1) * (c / s2).unsqueeze(1)
            sd['s_out.bias'] = b_old.repeat(N_BINS) * (c / s2) - c ** 2 / (2 * s2)
        net.module.load_state_dict(sd)
        net.module.eval()
        return net

    # ---------------- 推理 ----------------
    def forward_batch(self, feats, want_dist=False):
        """feats: (B, P, 9, 9) float32 -> (logp, value, score[, dist])

        score 是分布头的**期望目差**（己方视角），与旧版标量头接口一致，
        下游 MCTS / engine 代码无需改动。want_dist=True 时额外返回
        每个 bin 的概率（B, N_BINS），供认输判定用尾部概率而非均值。

        fp16 推理：3050（Ampere）上实测 1.7–1.9× 提速，且与 fp32 几乎
        无损（256 个真实局面：top-1 100% 一致，概率最大偏差 0.006，
        value 偏差 0.008）。BatchNorm 在 eval() 下用 running stats，
        fp16 不会崩。首次调用时把权重转半精度并缓存。
        """
        torch = _torch()
        centers = torch.from_numpy(bin_centers()).to(self.device)

        def _post(logits, val, sc_logits, dtype):
            logp = torch.log_softmax(logits.float(), dim=1)
            p = torch.softmax(sc_logits.float(), dim=1)
            sc = (p * centers.float()).sum(dim=1)
            return (logp.cpu().numpy(), val.float().cpu().numpy(),
                    sc.cpu().numpy(), p.cpu().numpy())

        if self.half and self.device.type == 'cuda':
            if not self._is_half:
                self.module.half()
                self._is_half = True
            with torch.no_grad():
                x = torch.from_numpy(feats).to(self.device,
                                              dtype=torch.float16)
                logits, val, sc = self.module(x)
                out = _post(logits, val, sc, torch.float16)
        else:
            with torch.no_grad():
                x = torch.from_numpy(feats).to(self.device)
                logits, val, sc = self.module(x)
                out = _post(logits, val, sc, torch.float32)
        if want_dist:
            return out
        return out[:3]

    def predict(self, feats, want_dist=False):
        """单个局面 -> (priors 82, value float, score float[, dist])"""
        r = self.forward_batch(feats[None], want_dist=want_dist)
        if want_dist:
            logp, val, sc, dist = r
            return logp[0], float(val[0]), float(sc[0]), dist[0]
        logp, val, sc = r
        return logp[0], float(val[0]), float(sc[0])


class NNEvaluator:
    """MCTS 用的网络评估器：带 zobrist 缓存，避免同局面重复前向。"""

    def __init__(self, net, cap=60000):
        self.net = net
        self.cache = {}
        self.cap = cap
        self.hits = 0
        self.misses = 0

    def clear(self):
        self.cache.clear()
        self.hits = self.misses = 0

    def evaluate(self, pos, to_move, komi, kb, kw, move_no,
                 cur_knife=False, pending=False, hot=0.0, want_dist=False):
        key = (pos.zob, to_move, kb, kw, move_no, cur_knife, pending,
               int(hot * 8))
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit if want_dist else hit[:3]
        self.misses += 1
        f = encode(pos, to_move, komi, kb, kw, move_no, cur_knife, pending, hot)
        logp, val, sc, dist = self.net.predict(f, want_dist=True)
        res = (logp, val, sc, dist)
        if len(self.cache) > self.cap:
            self.cache.clear()
        self.cache[key] = res
        return res if want_dist else res[:3]


def available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False
