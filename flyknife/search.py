"""MCTS 搜索 —— 本项目的核心创新点都在这里。

## 为什么普通围棋 AI 直接搬到飞刀规则上会崩

飞刀规则的本质是 **随机时机的"双下一手"**：系统在窗口内随机抽签，
被抽中的一方当回合连下两手。这带来三个普通围棋 AI 处理不了的问题：

1. **状态含隐藏变量**。AI 不知道飞刀何时来，只知道"还剩几把"。
   标准 PUCT 假设状态完全可观测，直接照搬会把对手的期望值算错。
2. **双下一手破坏"交替落子"假设**。交替落子是 MCTS 价值传播（negamax
   逐层取反）的基础。飞刀回合里同一方连走两手，若不特殊处理，
   价值会被错误地取反两次，评估直接反向。
3. **行动价值不平稳**。飞刀窗口内每一步的"机会成本"都在变：
   稳健的着手（不给自己留弱点）价值上升，激进的薄手价值下降。

## 三个对应机制（本引擎的贡献）

### A. 飞刀期望层（Expectimax over knife timing）
每回合先算"发刀概率 p"—— 这是**精确后验**而非拍脑袋常数：
把每方 2 把刀均匀撒在该方窗口内的回合上，则
    p = 剩余刀数 / 窗口内剩余本方回合数
（`rules.knife_hazard`）。然后同一节点下同时展开"发刀"与"不发刀"两支，
先验分别乘以 p 与 1-p。PUCT 会让访问数按 p 分布，于是节点的 Q 自然收敛到
    V = p·V_knife + (1-p)·V_normal
即 **随机博弈树 + 确定性子树** 的混合，等价于 Expectimax-MCTS。

### B. 飞刀节点的"同方续走"
飞刀回合第一手后节点标记 `pending`，第二手不回取反，回合结束才切对手。
这把 negamax 的符号修对了。

### C. 稳健性修正（robustness penalty）
窗口内对"留下明显弱点"的着手（自紧气、气紧薄块）额外降权，
降幅随对手下次拿刀概率 p_opp 线性增长 —— 因为对手拿到刀就能立刻双打它。

### 其它工程点
* RAVE/AMAF：9 路盘上收敛快一倍以上。
* 渐进加宽 + FPU 缩减 + 虚拟损失（并行自对弈用）。
* 终局用真数子（中国规则）覆盖估值，避免收官阶段估值漂移。
"""
import math
import random
import time

from .board import BLACK, CHEB, EMPTY, NEI, NPAD, POINTS, WHITE
from .eval import W, evaluate
from .policy import Policy, atari_risk, group_map, _GLB
from .rules import KNIFE_END, KNIFE_START, knife_hazard
from .state import SState

INF = 1e18

# 目差 -> 胜率口径的压缩尺度。与 nndata 里 `z = tanh(diff/8)` 一致：
# 9 路盘上 8 目差距大致对应 76% 胜率，20 目已接近必胜。
VALUE_SCALE = 8.0


def _to_value(diff):
    """目差 -> 胜率口径 [-1, 1]。终局回传必须走这里。"""
    return math.tanh(diff / VALUE_SCALE)


class Node:
    __slots__ = ('move', 'to_move', 'prior', 'N', 'Wsum', 'children',
                 'amaf_N', 'amaf_W', 'passes', 'kb', 'kw', 'pending',
                 'knife', 'terminal', 'score', 'virtual', 'expanded',
                 'psq')

    def __init__(self, move=-1, to_move=BLACK, prior=1.0):
        self.move = move
        self.to_move = to_move
        self.prior = prior
        self.N = 0
        self.Wsum = 0.0
        self.children = None
        self.amaf_N = 0
        self.amaf_W = 0.0
        self.passes = 0
        self.kb = 2
        self.kw = 2
        self.pending = False
        self.knife = False
        self.terminal = None
        self.score = 0.0
        self.virtual = 0
        self.expanded = False
        # 子节点先验平方和（PUCT 的 fpu 项用）。展开时算一次，
        # `_select` 不再每次遍历全部孩子重算。
        self.psq = 0.0

    def q(self):
        return self.Wsum / self.N if self.N > 0 else 0.0

    def amaf_q(self):
        return self.amaf_W / self.amaf_N if self.amaf_N > 0 else 0.0


class MCTS:
    def __init__(self, policy=None, c_puct=1.35, rave_k=700.0, komi=6.5,
                 mode='hidden', seed=None, robust=1.0,
                 window=(KNIFE_START, KNIFE_END), max_depth=200,
                 widening=2.4, fpu_reduction=0.22, knife_aware=True,
                 knife_w=None, knife_hot=None, value_fn=None):
        self.policy = policy or Policy(seed)
        self.c_puct = c_puct
        self.rave_k = rave_k
        self.komi = komi
        self.mode = mode
        self.rng = random.Random(seed)
        self.robust = robust
        self.window = window
        self.max_depth = max_depth
        self.widening = widening
        self.fpu_reduction = fpu_reduction
        self.knife_aware = knife_aware
        # 飞刀估值权重（None = 用 eval.W 的全局默认）
        self.knife_w = knife_w
        self.knife_hot = knife_hot
        # 外部价值函数（神经网络）：fn(st, node) -> 黑方视角分值
        # 为 None 时退回手写线性评估。
        self.value_fn = value_fn
        self.root = None
        self.st = None
        self.nodes = 0

    # ==================================================================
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
        self._expand(r)

    # ------------------------------------------------------------------
    def knife_p(self, node):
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
        if self.st.move_no + 1 > self.window[1]:
            return 0.0          # 窗口已过，未用的飞刀作废（与 rules 一致）
        return knife_hazard(self.st.move_no + 1, left, self.window)

    def _legal(self, st, mv):
        """试落一手再撒回，精确判定合法性（自杀/打劫/全局同形）。"""
        if mv < 0:
            return True
        rec = st.make(mv)
        if rec is None:
            return False
        st.unmake(rec)
        return True

    def _expand(self, node):
        st = self.st
        color = node.to_move
        p = self.knife_p(node)
        rob = 0.0
        okp = 0.0
        if self.robust > 0 and self.knife_aware and p < 0.999:
            opp_left = st.kw if color == BLACK else st.kb
            if opp_left > 0 and st.move_no + 1 <= self.window[1]:
                okp = knife_hazard(st.move_no + 1, opp_left, self.window)
                rob = self.robust
        cands = self.policy.candidates(st, topk=56, opp_knife_p=okp,
                                       robust=rob)
        # 合法性过滤：策略层只做启发式降权，自杀/打劫点仍可能排在最前。
        # 不过滤的话，加宽范围内可能全是非法手，搜索学不到东西，
        # 根节点的 best() 会把非法手当最佳着手反复输出。
        legal = [(pr, mv) for pr, mv in cands if self._legal(st, mv)]
        if not legal and cands:
            legal = [(pr, mv) for pr, mv in cands if mv < 0]
        cands = legal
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

    def _kids_normal(self, node, cands):
        color = node.to_move
        out = []
        for prior, mv in cands:
            ch = Node(mv, 3 - color, prior)
            ch.kb = node.kb
            ch.kw = node.kw
            out.append(ch)
        return out

    def _kids_knife(self, node, cands):
        color = node.to_move
        out = []
        for prior, mv in cands:
            ch = Node(mv, color, prior)
            ch.kb = node.kb - (1 if color == BLACK else 0)
            ch.kw = node.kw - (1 if color == WHITE else 0)
            ch.pending = True
            ch.knife = True
            out.append(ch)
        return out

    def _robust(self, mv, color):
        return 1.0

    # ------------------------------------------------------------------
    def _select(self, node):
        kids = node.children
        if not kids:
            return None
        sqrtN = math.sqrt(node.N + 1.0)
        cp = self.c_puct
        k = int(self.widening * math.sqrt(node.N) + 1.0)
        if k < len(kids):
            idxs = list(range(k))
            for j in range(k, len(kids)):
                if kids[j].N > 0:
                    idxs.append(j)
        else:
            idxs = range(len(kids))
        fpu = node.q() - self.fpu_reduction * math.sqrt(
            max(1e-9, node.psq))
        best = -1
        bestv = -INF
        same = node.to_move
        for j in idxs:
            ch = kids[j]
            n = ch.N + ch.virtual
            # 子节点 Q 以“子节点行棋方”为视角；飞刀续走节点与父同方，不取反
            sign = 1.0 if ch.to_move == same else -1.0
            q = ch.q() * sign if n > 0 else fpu
            if ch.amaf_N > 0 and n > 0:
                beta = ch.amaf_N / (ch.amaf_N + n + n * ch.amaf_N / self.rave_k)
                q = (1.0 - beta) * q + beta * (ch.amaf_q() * sign)
            v = q + cp * ch.prior * sqrtN / (1.0 + n)
            if v > bestv:
                bestv = v
                best = j
        return best

    # ------------------------------------------------------------------
    def run(self, playouts=400, time_limit=None):
        t0 = time.perf_counter()
        i = 0
        while i < playouts:
            self.playout()
            i += 1
            if time_limit is not None and (i & 15) == 0:
                if time.perf_counter() - t0 > time_limit:
                    break
        return self.root

    def playout(self):
        st = self.st
        node = self.root
        path = [node]
        ops = []
        while True:
            if node.terminal is not None:
                break
            if not node.expanded:
                term = self._terminal(node)
                if term is not None:
                    node.terminal = term
                    break
                self._expand(node)
                self.nodes += len(node.children)
                break
            j = self._select(node)
            if j < 0:
                break
            ch = node.children[j]
            if ch.move < 0:
                st.make(None)
                ops.append(('p',))
            else:
                r = st.make(ch.move)
                if r is None:
                    break
                ops.append(('m', r))
            if not ch.pending:
                st.end_turn()
                ops.append(('t',))
            path.append(ch)
            node = ch
            if len(path) > self.max_depth:
                break
        v_black = (node.terminal if node.terminal is not None
                   else self._leaf_value(node))
        moves = set()
        for op in ops:
            if op[0] == 'm':
                moves.add(op[1][0])
        for nd in path:
            nd.N += 1
            s = v_black if nd.to_move == BLACK else -v_black
            nd.Wsum += s
            kids = nd.children
            if kids:
                for ch in kids:
                    if ch.move in moves:
                        ch.amaf_N += 1
                        ch.amaf_W += s
        for op in reversed(ops):
            if op[0] == 't':
                st.end_turn()
            elif op[0] == 'p':
                st.unmake(True)
            else:
                st.unmake(op[1])

    def _terminal(self, node):
        """终局返回值：**必须与叶子估值同尺度**（胜率口径 [-1,1]）。

        旧版直接返回 `st.score()`（目差），而叶子是网络 value（±1 胜率）。
        两者混进同一棵树的 Q 里，PUCT 就变成“最大化目数”——实测第 52 手
        根节点三个候选 Q 是 +13.88 / +16.68 / -1.65，搜索会为了多 3 目
        而选一个把自己 33 子大块送死的手（真正该看的是胜率）。
        这里用 tanh(diff/8) 压到 [-1,1]，与 nndata 里 `z` 的构造一致。
        """
        if node.passes >= 2:
            if node.kb == 0 and node.kw == 0:
                return _to_value(self.st.score(self.komi))
            return None
        if self.st.move_no >= 260:
            return _to_value(self.st.score(self.komi))
        return None

    def _leaf_value(self, node):
        """叶子估值。**必须返回胜率口径 [-1,1]**。

        没有 value_fn 时走手写 `evaluate()`，它返回的是**目差**
        （9 路盘上动辄 ±30）。不压缩就直接回传，就会与终局值、与
        网络 value 混尺度，PUCT 退化成“最大化目数”。
        `_to_value` 用 tanh(diff/8) 压到同一尺度。
        """
        if self.value_fn is not None:
            v = self.value_fn(self.st, node)
            return v if node.to_move == BLACK else -v
        st = self.st
        b = st.pos.b
        hot = 0.0
        seen = set()
        for i in POINTS:
            v = b[i]
            if v == EMPTY or i in seen:
                continue
            g, l = st.pos.group(i)
            for p in g:
                seen.add(p)
            if len(l) <= 2:
                hot += 0.35
        hot = min(1.0, hot / 6.0)
        kn = {BLACK: node.kb, WHITE: node.kw}
        v = evaluate(st.pos, node.to_move, self.komi, kn, node.pending, hot,
                     knife_w=self.knife_w, knife_hot=self.knife_hot)
        v = _to_value(v)
        return v if node.to_move == BLACK else -v

    # ------------------------------------------------------------------
    # 期望层的「同着手多分支」聚合
    #
    # 当 0 < p < 1 时，同一个候选点会同时存在「发刀分支」与「不发刀分支」
    # 两个子节点。落子选择必须按着手聚合访问数，否则一个着手的访问量
    # 被劈成两半，argmax 会选到「分支」而不是「着手」——这是期望层
    # 最隐蔽的失效点。
    def _by_move(self):
        """{move: [child, ...]}，保持首次出现顺序。"""
        out = {}
        for c in self.root.children:
            out.setdefault(c.move, []).append(c)
        return out

    def move_stats(self):
        """按着手聚合的 [(move, N_total, Q_persp)]，已按访问数降序。

        Q 用访问数加权平均，自然就是 p·Q_knife + (1-p)·Q_normal。
        """
        rows = []
        for mv, brs in self._by_move().items():
            n = sum(b.N for b in brs)
            if n <= 0:
                rows.append((mv, 0, 0.0))
                continue
            q = sum(b.Wsum for b in brs) / float(n)
            rows.append((mv, n, q))
        rows.sort(key=lambda r: r[1], reverse=True)
        return rows

    def best(self, temperature=0.0):
        """返回最佳着手对应的子节点。

        先按着手聚合访问数选出最佳着手，再在该着手的分支里取访问最多的
        那个节点（飞刀回合时它的 children 就是第二手的候选）。
        """
        kids = self.root.children
        if not kids:
            return None
        groups = self._by_move()
        if temperature <= 1e-6:
            mv = max(groups, key=lambda m: sum(c.N for c in groups[m]))
            return max(groups[mv], key=lambda c: c.N)
        mvs = list(groups)
        ns = [sum(c.N for c in groups[m]) for m in mvs]
        ws = [max(n, 1) ** (1.0 / temperature) for n in ns]
        tot = sum(ws)
        r = self.rng.random() * tot
        acc = 0.0
        pick = mvs[0]
        for m, w in zip(mvs, ws):
            acc += w
            if r <= acc:
                pick = m
                break
        return max(groups[pick], key=lambda c: c.N)

    def distribution(self, topk=10):
        rows = self.move_stats()[:topk]
        tot = max(1, sum(r[1] for r in rows))
        return [(mv, n / float(tot), q, n) for mv, n, q in rows]

    def pv(self, depth=6):
        out = []
        nd = self.root
        for _ in range(depth):
            if not nd.children:
                break
            groups = {}
            for c in nd.children:
                groups.setdefault(c.move, []).append(c)
            mv = max(groups, key=lambda m: sum(c.N for c in groups[m]))
            best = max(groups[mv], key=lambda c: c.N)
            if best.N == 0:
                break
            out.append((best.move, best.to_move))
            nd = best
        return out
