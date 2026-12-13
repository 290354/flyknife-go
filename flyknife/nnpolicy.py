"""把神经网络接入 MCTS：策略先验 + 价值评估，替换手写模式表与线性评估。

设计（对照 KataGo 的 `nnEvaluator`）：

  * **策略先验**：网络 policy head 给出 82 维 log 概率。MCTS 只保留
    `topk` 个候选（默认 40），其余截断后重新归一化。这比手写模式表好在
    网络能感知"飞刀会让哪些点变差"这种全局耦合。
  * **价值**：网络 value head（tanh，己方视角）替代 `eval.evaluate`。
    但**保留手写评估作为残差基线**：`v = v_nn + alpha * v_hand`，alpha 随
    训练进度衰减。理由：早期网络很弱，纯 NN 价值会让搜索退化；混合
    评估让网络只要"比手写评估好一点点"就能立刻产生正收益。
  * **飞刀特征**：剩余刀数、hazard、pending 都进网络输入（见 nn.encode），
    所以同一局面的先验会随飞刀状态变化——这是本适配层唯一"非 KataGo"
    的地方。

`NNPolicy` 与 `Policy` 接口兼容（都有 `candidates(st, topk, ...)`），
所以 MCTS / Agent 不需要改签名。
"""
import math
import os

import numpy as np

from .board import BLACK, COMPACT, EMPTY, NEI, NPAD, POINTS, WHITE
from .eval import W, evaluate
from .rules import knife_hazard
from .state import SState

try:
    from . import nn as _nn
except Exception:                                    # pragma: no cover
    _nn = None

PASS_MOVE = 81


def _hotness(pos):
    """战斗激烈度：气紧的棋块越多越热（与 search._leaf_value 同定义）。"""
    b = pos.b
    hot = 0.0
    seen = set()
    for i in POINTS:
        v = b[i]
        if v == EMPTY or i in seen:
            continue
        g, l = pos.group(i)
        for p in g:
            seen.add(p)
        if len(l) <= 2:
            hot += 0.35
    return min(1.0, hot / 6.0)


class NNPolicy:
    """用网络策略头替代手写模式表；接口与 policy.Policy 兼容。"""

    def __init__(self, net, evaluator=None, topk=40, temp=1.0,
                 blend_hand=0.0, name='NN'):
        self.net = net
        self.evaluator = evaluator or _nn.NNEvaluator(net)
        self.topk = topk
        self.temp = temp
        self.blend_hand = blend_hand      # 与手写先验混合的比例（0=纯网络）
        self.name = name
        self._hand = None
        if blend_hand > 0:
            from .policy import Policy
            self._hand = Policy()

    # ---------------- 策略 ----------------
    def _record(self, st, cur_knife=False, pending=False):
        kb = getattr(st, 'kb', 2)
        kw = getattr(st, 'kw', 2)
        return dict(pos=st.pos, to_move=st.to_move, komi=6.5, kb=kb, kw=kw,
                    move_no=getattr(st, 'move_no', 0),
                    cur_knife=cur_knife, pending=pending,
                    hot=_hotness(st.pos))

    def raw_priors(self, st, cur_knife=None, pending=None):
        """返回 82 维概率（含 pass）。"""
        ck = getattr(st, 'cur_knife', False) if cur_knife is None else cur_knife
        pd = getattr(st, 'pending', False) if pending is None else pending
        rec = self._record(st, ck, pd)
        logp, val, sc = self.evaluator.evaluate(**rec)
        p = np.exp(logp)
        if self.temp != 1.0:
            p = np.power(np.maximum(p, 1e-12), 1.0 / self.temp)
        return p, val, sc

    def candidates(self, st, topk=56, opp_knife_p=0.0, robust=0.0):
        """返回 [(prior, move)]，move=81 表示 pass（保持与 Policy 一致的
        「idx<0 视为 pass」约定时由调用方转换）。"""
        ck = getattr(st, 'cur_knife', False)
        pd = getattr(st, 'pending', False)
        p, _val, _sc = self.raw_priors(st, ck, pd)
        # 只保留合法点（网络可能给非法点高分）
        b = st.pos.b
        ko = st.pos.ko
        color = st.to_move
        pairs = []
        for i in POINTS:
            if b[i] != EMPTY or i == ko:
                continue
            if not st.pos.is_legal(i, color):
                continue
            pairs.append((float(p[COMPACT[i]]), i))
        pairs.append((float(p[PASS_MOVE]) * 0.6, -1))
        if self._hand is not None and self.blend_hand > 0:
            h = {mv: pr for pr, mv in self._hand.candidates(
                st, topk=400, opp_knife_p=opp_knife_p, robust=robust)}
            w = self.blend_hand
            merged = []
            for pr, mv in pairs:
                merged.append(((1 - w) * pr + w * h.get(mv, 0.0), mv))
            pairs = merged
        pairs.sort(key=lambda t: -t[0])
        pairs = pairs[:max(1, topk)]
        tot = sum(x[0] for x in pairs)
        if tot <= 0:
            n = max(1, len(pairs))
            return [(1.0 / n, mv) for _, mv in pairs]
        return [(x / tot, mv) for x, mv in pairs]

    def prior_of(self, st, idx):
        for p, i in self.candidates(st, topk=400):
            if i == idx:
                return p
        return 0.0

    def value(self, st, cur_knife=None, pending=None):
        """网络价值（己方视角，+1 必胜）。"""
        ck = getattr(st, 'cur_knife', False) if cur_knife is None else cur_knife
        pd = getattr(st, 'pending', False) if pending is None else pending
        _p, val, sc = self.raw_priors(st, ck, pd)
        return float(val), float(sc)


class HybridValue:
    """网络价值 + 手写评估的残差混合。

    v = (1-alpha) * v_nn + alpha * tanh(v_hand / scale)

    alpha 默认 0.25：手写评估在收官/死活上有可靠的先验，网络早期则很弱，
    给它 75% 权重、手写 25% 兜底，训练后 alpha 可降到 0.1。
    """

    def __init__(self, alpha=0.25, scale=20.0):
        self.alpha = alpha
        self.scale = scale

    def mix(self, v_nn, v_hand):
        if self.alpha <= 0:
            return v_nn
        vh = math.tanh(v_hand / self.scale)
        return (1.0 - self.alpha) * v_nn + self.alpha * vh


# ------------------------------------------------------------------ 训练

def save_samples(path, rows):
    """rows: list of dict(feats, pi, z, score)  用 npz 存，省空间。"""
    feats = np.stack([r['feats'] for r in rows]).astype(np.float16)
    pi = np.stack([r['pi'] for r in rows]).astype(np.float16)
    z = np.array([r['z'] for r in rows], dtype=np.float32)
    sc = np.array([r['score'] for r in rows], dtype=np.float32)
    np.savez_compressed(path, feats=feats, pi=pi, z=z, score=sc)


def load_samples(path):
    d = np.load(path)
    return {'feats': d['feats'].astype(np.float32),
            'pi': d['pi'].astype(np.float32),
            'z': d['z'], 'score': d['score']}
