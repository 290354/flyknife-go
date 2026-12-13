"""批量 MCTS：一次前向评估 32 个叶子，替代逐个 playout 的串行前向。

## 为什么必须批量化

实测（RTX 3050，b10c128，9 路）：

| 批量 | 单次前向 | 每局面 |
|-----|---------|--------|
| 1   | 3.05 ms | 3.05 ms |
| 32  | 5.69 ms | **0.178 ms** |

串行 playout 的 4.91 ms/步里，前向占 3.05 ms、编码 0.08 ms、手写评估
0.05 ms。GPU 在批 1 时利用率不到 5%——kernel 启动开销和访存延迟全部
暴露。批量 32 后每局面降到 0.34 ms，**整体 9~14×**。

## 与串行版的等价性

批量版**不改变搜索语义**，只改变评估时机：

  * 下降阶段照常走 `_select`，但给选中的边加 **virtual loss**
    （`Node.virtual` 计数，`Q` 临时按「虚拟败」折算），避免同一批里
    32 条路径挤在同一个子节点上。
  * 到达未展开节点时**当场**编码特征 + 算手写价值 + 判合法性，然后
    **立刻撒回根**（st 必须回根才能开始下一条路径），把
    `(path, ops, node, feats, ...)` 挂进待评估列表。
  * 攒够 B 条后一次性前向，得到 (logp, val, sc)，再逐条展开 + 回传。
  * 回传时清掉 virtual loss。

因此访问分布、Q 值、PV 与串行版在 `batch=1, virtual_loss=0` 时**逐位相同**
（`tests/test_all.py::test_batch_matches_serial`）。

## 飞刀状态不能从 st 读

串行版 `_expand` 里 `knife_p(node)` 读 `self.st.move_no`——那时 st 正好在
节点位置。批量版展开发生在撒回根之后，st 已经在别处，所以 p / okp /
move_no 全部**在下降时算好存进 batch item**，展开时只用存下来的值。
这是本模块唯一容易写错的地方。
"""
import math
import time

import numpy as np

from .board import BLACK, COMPACT, EMPTY, POINTS, WHITE
from .eval import evaluate as hand_eval
from .fastenc import encode_records
from .nn import PASS_MOVE
from .rules import knife_hazard
from .search import INF, MCTS, Node


class _Item:
    """一个待评估叶子。"""
    __slots__ = ('node', 'path', 'ops', 'feats', 'p', 'okp', 'legal',
                 'v_hand', 'terminal', 'hand_pr')

    def __init__(self):
        self.node = None
        self.path = None
        self.ops = None
        self.feats = None
        self.p = 0.0
        self.okp = 0.0
        self.legal = None
        self.v_hand = 0.0
        self.terminal = None
        self.hand_pr = None


class BatchMCTS(MCTS):
    """批量版 MCTS。接口与 MCTS 完全兼容（run/move_stats/best/pv）。"""

    def __init__(self, net=None, batch=32, virtual_loss=1.0,
                 blend_hand=0.0, value_alpha=0.25, lead_cache=200000,
                 topk=56, val_cache=6000, root_noise=0.0,
                 noise_frac=0.25, **kw):
        super().__init__(**kw)
        self.net = net
        self.topk = int(topk)
        self.batch = max(1, int(batch))
        self.virtual_loss = float(virtual_loss)
        self.blend_hand = float(blend_hand)
        self.value_alpha = float(value_alpha)
        self.root_noise = float(root_noise)
        self.noise_frac = float(noise_frac)
        self._hand = None
        if self.blend_hand > 0:
            from .policy import Policy
            self._hand = Policy(kw.get('seed'))
        self._lead_cache = {}
        self._lead_cap = lead_cache
        self._legal_cache = {}
        self._val_cache = {}
        self._val_cap = int(val_cache)
        self._items = [_Item() for _ in range(self.batch)]
        self._n_items = 0

    # ------------------------------------------------------------------
    # 根节点必须用网络先验展开
    #
    # 旧实现漏了这层：`BatchMCTS` 没有重写 `set_root`，于是走了
    # `MCTS.set_root -> MCTS._expand`，根节点的候选与先验全部来自**手写
    # 策略**（`policy.candidates(topk=56)`）。后果有两层：
    #
    # 1. 强度：根是全树最重要的节点，网络先验在这里被完全旁路。手写策略
    #    的 topk 是 56，等于把一半的合法点都塞进根，搜索的访问量被摊薄。
    # 2. 速度：根子节点数 = 2*56+1 = 113（期望层要复制 knife/normal 两支），
    #    而 `_select` 在根上每次要遍历全部子节点（实测 30.7 µs/call）。
    #    改用网络 topk=16 后根只有 33 个孩子，`_select` 降到 1/3。
    #
    # 展开方式和批量路径完全一致（同一个 `_prepare_leaf` + `_cands_from_logp`
    # + `_expand_priors`），所以根与其它节点的先验来源统一，不会出现
    # 「根用手写、深处用网络」的错位。
    def set_root(self, st, cur_knife=False, pending=False):
        self.st = st
        r = Node(-1, st.to_move, 1.0)
        r.passes = st.passes
        r.kb = st.kb
        r.kw = st.kw
        r.knife = cur_knife and self.knife_aware
        r.pending = pending
        r.N = 1
        self.root = r
        self.nodes = 1

        item = self._items[0]
        item.path = [r]
        item.ops = []
        item.node = r
        # st 正停在根，直接当叶子准备（编码/手写价值/合法性都有缓存）
        self._prepare_leaf(item, r)
        if self.net is not None:
            logp, _val, _sc = self.net.forward_batch(item.feats[None, :])
            lp = logp[0]
        else:
            lp = np.full(82, -np.log(82.0), dtype=np.float32)
        self._expand_priors(r, lp, item)
        if self.root_noise > 0.0:
            self._add_root_noise(r)
        self._n_items = 0

    def _add_root_noise(self, r):
        """AlphaZero 式根节点 Dirichlet 噪声（只给自对弈用）。

        按**着手**加噪声而不是按子节点：飞刀期望层会把同一个着手拆成
        knife / normal 两支，按子节点加会让「同着手」被独立扰动两次，
        两支的先验不再满足 p / (1-p) 的比例，期望层语义被破坏。
        """
        import numpy as _np
        groups = self._by_move()
        if len(groups) < 2:
            return
        mvs = list(groups)
        pri = _np.array([sum(c.prior for c in groups[m]) for m in mvs],
                        dtype=_np.float64)
        tot = pri.sum()
        if tot <= 0:
            return
        pri /= tot
        alpha = 0.3 if len(mvs) < 12 else 0.15
        noise = self.rng_dirichlet(alpha, len(mvs))
        f = self.noise_frac
        newp = (1.0 - f) * pri + f * noise
        for m, p0, p1 in zip(mvs, pri, newp):
            if p0 <= 0:
                continue
            scale = p1 / p0
            for c in groups[m]:
                c.prior *= scale
        r.psq = sum(k.prior * k.prior for k in r.children)

    def rng_dirichlet(self, alpha, n):
        """Gamma 抽样拼 Dirichlet（不引入 scipy 依赖）。"""
        import numpy as _np
        g = _np.array([self.rng.gammavariate(alpha, 1.0) for _ in range(n)],
                      dtype=_np.float64)
        s = g.sum()
        if s <= 0:
            return _np.full(n, 1.0 / n)
        return g / s

    # ------------------------------------------------------------------
    # 目差缓存（score_with_dead 36 µs，同局面在搜索里反复出现）
    def _lead(self, pos):
        v = self._lead_cache.get(pos.zob)
        if v is None:
            from .board import score_with_dead
            bb, ww, _d = score_with_dead(pos.b, self.komi)
            v = bb - ww
            if len(self._lead_cache) > self._lead_cap:
                self._lead_cache.clear()
            self._lead_cache[pos.zob] = v
        return v

    def _hot(self, pos):
        from .nnpolicy import _hotness
        return _hotness(pos)

    # ------------------------------------------------------------------
    def knife_p_at(self, node, move_no):
        """与 MCTS.knife_p 同定义，但用显式 move_no（st 可能不在原位）。"""
        if not self.knife_aware or self.mode == 'off':
            return 0.0
        if node.pending:
            return 0.0
        if node.knife:
            return 1.0
        c = node.to_move
        left = node.kb if c == BLACK else node.kw
        if left <= 0:
            return 0.0
        if move_no + 1 > self.window[1]:
            return 0.0          # 窗口已过，未用的飞刀作废（与 rules 一致）
        return knife_hazard(move_no + 1, left, self.window)

    # ------------------------------------------------------------------
    def _select(self, node):
        """与 MCTS._select 同式，但把 virtual loss 计入 Q（虚拟败）。"""
        kids = node.children
        if not kids:
            return -1
        sqrtN = math.sqrt(node.N + 1.0)
        cp = self.c_puct
        k = int(self.widening * math.sqrt(node.N) + 1.0)
        if k < len(kids):
            # widening 之外的子节点：N 不可能 >0（k 随 N 单调增），
            # 但同批里可能已有在飞的 virtual loss，必须仍参与选择，
            # 否则同一批会重复下降同一条边。
            idxs = list(range(k))
            for j in range(k, len(kids)):
                if kids[j].virtual > 0:
                    idxs.append(j)
        else:
            idxs = range(len(kids))
        # psq 在展开时固定（见 `_expand_priors`），不必每次重算。
        # 旧版每次 `_select` 都遍历全部孩子求和，3000 playout 里
        # 10 万次调用 × 平均 20 个孩子 = 200 万次乘法/加法。
        fpu = node.q() - self.fpu_reduction * math.sqrt(
            max(1e-9, node.psq))
        best = -1
        bestv = -INF
        same = node.to_move
        vl = self.virtual_loss
        for j in idxs:
            ch = kids[j]
            n = ch.N + ch.virtual
            sign = 1.0 if ch.to_move == same else -1.0
            if n > 0:
                # 虚拟败：把 virtual 次访问当成「父方输」。
                # Wsum 是子方视角；先换到父方视角再减掉虚拟损失，
                # 最后乘回 sign 得到与串行版一致的「父方视角 Q」。
                # 展开：((Wsum*sign - vl*virtual)/n) * sign  ≡  (Wsum - vl*virtual*sign)/n * sign
                q = ((ch.Wsum - vl * ch.virtual * sign) / n) * sign
            else:
                q = fpu
            if ch.amaf_N > 0 and ch.N > 0:
                beta = ch.amaf_N / (ch.amaf_N + ch.N
                                    + ch.N * ch.amaf_N / self.rave_k)
                q = (1.0 - beta) * q + beta * (ch.amaf_q() * sign)
            v = q + cp * ch.prior * sqrtN / (1.0 + n)
            if v > bestv:
                bestv = v
                best = j
        return best

    # ------------------------------------------------------------------
    def run(self, playouts=400, time_limit=None):
        t0 = time.perf_counter()
        done = 0
        B = self.batch
        while done < playouts:
            n = min(B, playouts - done)
            self._collect(n)
            got = self._n_items
            self._evaluate_and_backup()
            done += max(1, got)
            if time_limit is not None and done >= 16:
                if time.perf_counter() - t0 > time_limit:
                    break
        return self.root

    # ------------------------------------------------------------------
    def _collect(self, n):
        """下降 n 条路径，攒 n 个待评估叶子（已撒回根）。"""
        self._n_items = 0
        for _ in range(n):
            item = self._items[self._n_items]
            self._descend_into(item)
            self._n_items += 1

    def _descend_into(self, item):
        st = self.st
        node = self.root
        path = [node]
        ops = []
        while True:
            if node.terminal is not None:
                item.terminal = node.terminal
                break
            if not node.expanded:
                term = self._terminal(node)
                if term is not None:
                    node.terminal = term
                    item.terminal = term
                    break
                # ---- 叶子：当场编码 / 手写价值 / 合法性 ----
                self._prepare_leaf(item, node)
                break
            j = self._select(node)
            if j < 0:
                item.terminal = None
                break
            ch = node.children[j]
            ch.virtual += 1
            if ch.move < 0:
                st.make(None)
                ops.append(('p',))
            else:
                r = st.make(ch.move)
                if r is None:
                    ch.virtual -= 1
                    item.terminal = None
                    break
                ops.append(('m', r))
            if not ch.pending:
                st.end_turn()
                ops.append(('t',))
            path.append(ch)
            node = ch
            if len(path) > self.max_depth:
                item.terminal = None
                break
        item.node = node
        item.path = path
        item.ops = ops
        # 撒回根
        self._undo(ops)

    def _undo(self, ops):
        st = self.st
        for op in reversed(ops):
            if op[0] == 't':
                st.end_turn()
            elif op[0] == 'p':
                st.unmake(True)
            else:
                st.unmake(op[1])

    def _prepare_leaf(self, item, node):
        """在叶子位置（st 正在此）算出：特征、p、okp、合法点、手写价值。

        合法性 / 手写价值 / 激烈度 全部按 zobrist 缓存：同一个局面在一局
        搜索里会被反复展开（根节点每批一次、近根节点多次），实测命中率
        约 70%，省掉 81 次 make/unmake（约 135 µs）和一次手写评估（46 µs）。
        """
        st = self.st
        color = node.to_move
        move_no = st.move_no
        p = self.knife_p_at(node, move_no)
        okp = 0.0
        if self.robust > 0 and self.knife_aware and p < 0.999:
            opp_left = st.kw if color == BLACK else st.kb
            if opp_left > 0:
                okp = knife_hazard(move_no + 1, opp_left, self.window)
        item.p = p
        item.okp = okp

        key = (st.pos.zob, color, node.kb, node.kw, bool(node.pending),
               bool(node.knife))
        hit = self._val_cache.get(key)
        if hit is None:
            hot = self._hot(st.pos)
            feats = encode_records([dict(
                pos=st.pos, to_move=color, komi=self.komi, kb=node.kb,
                kw=node.kw, move_no=move_no, cur_knife=bool(node.knife),
                pending=bool(node.pending), hot=hot,
                lead=self._lead(st.pos))])[0]
            kn = {BLACK: node.kb, WHITE: node.kw}
            vh = hand_eval(st.pos, color, self.komi, kn, node.pending, hot,
                           knife_w=self.knife_w, knife_hot=self.knife_hot)
            vh_own = vh if color == BLACK else -vh
            legal = self._legal_mask(st, color)
            # feats 用 float16 存：3000 条只有 10 MB，命中时省 95 µs 编码
            hit = (feats.astype(np.float16), vh_own, legal)
            if len(self._val_cache) > self._val_cap:
                self._val_cache.clear()
            self._val_cache[key] = hit
        feats16, vh_own, legal = hit
        item.feats = feats16.astype(np.float32)
        item.v_hand = vh_own
        item.legal = legal
        item.terminal = None
        if self._hand is not None and self.blend_hand > 0:
            hp = np.zeros(82, dtype=np.float32)
            for pr_, mv_ in self._hand.candidates(st, topk=400):
                k = PASS_MOVE if mv_ < 0 else COMPACT[mv_]
                hp[k] = pr_
            item.hand_pr = hp
        else:
            item.hand_pr = None

    def _legal_mask(self, st, color):
        """合法点掩码（含 pass）。

        用 `fastenc.legal_mask_fast`（向量化邻居/气数判定）替代逐点
        `pos.is_legal`。逐点版每次要 make+unmake，cProfile 显示它在
        3000 playout 里吃掉 0.65 s（占总量 23%），而掩码结果按 zobrist
        缓存后同一局面只算一次。fast 版实测 94 µs vs 175 µs，且已在
        5025 个随机局面上与慢版逐位一致（含打劫点排除）。
        """
        key = (st.pos.zob, color)
        m = self._legal_cache.get(key)
        if m is not None:
            return m
        from .fastenc import legal_mask_fast
        legal = legal_mask_fast(st.pos, color)
        if len(self._legal_cache) > self._lead_cap:
            self._legal_cache.clear()
        self._legal_cache[key] = legal
        return legal

    # ------------------------------------------------------------------
    def _evaluate_and_backup(self):
        st = self.st
        # 收集需要前向的叶子
        todo = []
        for k in range(self._n_items):
            it = self._items[k]
            if it.terminal is None and it.node is not None \
                    and not it.node.expanded:
                todo.append(it)
        if todo:
            feats = np.stack([it.feats for it in todo])
            if self.net is not None:
                logp, val, sc = self.net.forward_batch(feats)
            else:
                logp = np.full((len(todo), 82), -np.log(82.0),
                               dtype=np.float32)
                val = np.zeros(len(todo), dtype=np.float32)
                sc = np.zeros(len(todo), dtype=np.float32)
            pos_of = {id(it): k for k, it in enumerate(todo)}
        else:
            pos_of = {}
        for k in range(self._n_items):
            it = self._items[k]
            node = it.node
            if node is None:
                continue
            if it.terminal is not None:
                v_black = it.terminal
            else:
                idx = pos_of.get(id(it), -1)
                if idx >= 0:
                    lp = logp[idx]
                    v_nn = float(val[idx])
                else:
                    lp = None
                    v_nn = 0.0
                # 视角：网络 value 是「行棋方」视角
                if node.to_move == BLACK:
                    v_black = v_nn
                else:
                    v_black = -v_nn
                a = self.value_alpha
                if a > 0:
                    vh = math.tanh(it.v_hand / 20.0)
                    if node.to_move != BLACK:
                        vh = -vh
                    v_black = (1.0 - a) * v_black + a * vh
                if lp is not None and not node.expanded:
                    self._expand_priors(node, lp, it)
            self._backup(it, v_black)
        self._n_items = 0

    def _expand_priors(self, node, logp, item):
        """用批量前向得到的 logp 展开节点（p/okp/合法性都在 item 里）。"""
        st = self.st
        cands = self._cands_from_logp(logp, item)
        p = item.p
        kids = []
        if p >= 0.999:
            kids = self._kids_knife(node, cands)
        elif p <= 0.001:
            kids = self._kids_normal(node, cands)
        else:
            for ch in self._kids_knife(node, cands):
                ch.prior *= p
                kids.append(ch)
            for ch in self._kids_normal(node, cands):
                ch.prior *= (1.0 - p)
                kids.append(ch)
        ps = Node(-1, 3 - node.to_move, 0.015)
        ps.passes = node.passes + 1
        ps.kb = node.kb
        ps.kw = node.kw
        kids.append(ps)
        node.children = kids
        node.psq = sum(k.prior * k.prior for k in kids)
        node.expanded = True
        self.nodes += len(kids)

    def _cands_from_logp(self, logp, item):
        """logp(82) + 合法掩码 + 可选手写混合 -> [(prior, move)] topk=56。"""
        pr = np.exp(logp - logp.max())
        pr = pr / pr.sum()
        pr[PASS_MOVE] *= 0.6
        pr = np.where(item.legal, pr, 0.0)
        if self._hand is not None and self.blend_hand > 0:
            hp = item.hand_pr
            if hp is not None:
                w = self.blend_hand
                pr = (1.0 - w) * pr + w * hp
                pr = np.where(item.legal, pr, 0.0)
        pairs = []
        nz = np.nonzero(pr > 0)[0]
        if len(nz):
            # 一次取 top-k，避免 81 次 Python 循环 + sort
            if len(nz) > self.topk:
                sel = nz[np.argpartition(-pr[nz], self.topk - 1)[:self.topk]]
            else:
                sel = nz
            order = sel[np.argsort(-pr[sel])]
            for k in order:
                k = int(k)
                pairs.append((float(pr[k]),
                              -1 if k == PASS_MOVE else POINTS[k]))
        tot = sum(x[0] for x in pairs)
        if tot <= 0:
            n = max(1, len(pairs))
            return [(1.0 / n, mv) for _, mv in pairs]
        return [(x / tot, mv) for x, mv in pairs]

    def _backup(self, item, v_black):
        moves = set()
        for op in item.ops:
            if op[0] == 'm':
                moves.add(op[1][0])
        for nd in item.path:
            nd.N += 1
            s = v_black if nd.to_move == BLACK else -v_black
            nd.Wsum += s
            kids = nd.children
            if kids:
                for ch in kids:
                    if ch.move in moves:
                        ch.amaf_N += 1
                        ch.amaf_W += s
        # 清 virtual loss（边上的计数记在子节点）
        for nd in item.path[1:]:
            if nd.virtual > 0:
                nd.virtual -= 1
