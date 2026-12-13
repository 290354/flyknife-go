"""对局引擎：把 GameState（规则）与 MCTS（搜索）粘起来，并提供 AI 棋手。"""
import time

from .board import BLACK, EMPTY, POINTS, WHITE, XY, to_idx
from .eval import Pos, W
from .policy import Policy
from .rules import GameState, IllegalMove, knife_hazard
from .search import MCTS
from .state import SState


def to_sstate(gs):
    """GameState -> SState（搜索用）。"""
    st = SState.__new__(SState)
    st.pos = gs.search_pos
    st.to_move = gs.to_move
    st.passes = gs.passes
    st.move_no = gs.move_number
    st.hist = gs.search_hist
    st.kb = gs.knives_left[BLACK]
    st.kw = gs.knives_left[WHITE]
    st.pending = gs.pending_second
    st.cur_knife = gs.cur_knife
    return st


class Agent:
    """飞刀围棋 AI。

    参数
    ----
    playouts : 每手模拟次数（与 time_limit 二选一，谁先到算谁）
    time_limit : 每手思考秒数
    mode : 'hidden'（与真实平台一致，不知道何时发刀）/ 'open' / 'off'
    knife_aware : 是否启用飞刀期望层 + 稳健性修正（关掉就是普通 MCTS 基线）
    """

    def __init__(self, playouts=800, time_limit=None, mode='hidden',
                 knife_aware=True, policy=None, seed=None, komi=6.5,
                 c_puct=1.35, robust=1.0, temperature=0.0, name=None,
                 knife_w=None, knife_hot=None, net=None, nn_blend=0.0,
                 value_alpha=0.25, batch=64, topk=16, virtual_loss=1.0,
                 root_noise=0.0, noise_frac=0.25, resign_threshold=None,
                 resign_streak=2):
        self.playouts = playouts
        self.time_limit = time_limit
        self.mode = mode
        self.knife_aware = knife_aware
        self.seed = seed
        self.komi = komi
        self.c_puct = c_puct
        self.robust = robust
        self.temperature = temperature
        self.knife_w = knife_w
        self.knife_hot = knife_hot
        self.net = net
        self.nn_blend = float(nn_blend)
        self.value_alpha = float(value_alpha)
        self.batch = int(batch)
        self.topk = int(topk)
        self.virtual_loss = float(virtual_loss)
        self.root_noise = float(root_noise)
        self.noise_frac = float(noise_frac)
        # 认输：None 关闭；给一个目数阈值（如 25.0）时，连续 resign_streak
        # 手搜索根节点估值都低于 -阈值 就投子。没有这个机制时 AI 会一路
        # 填到 260 手强制终局——既浪费算力，也让自对弈数据被大量垃圾
        # 尾盘污染（实测 nn1 自对弈 146 手时盘面已是 79 子对 0 子）。
        self.resign_threshold = resign_threshold
        self.resign_streak = int(resign_streak)
        self._resign_run = 0
        self.value_fn = None
        if net is not None:
            from .nnpolicy import NNPolicy, HybridValue
            self._hybrid = HybridValue(alpha=value_alpha)
            self.policy = NNPolicy(net, topk=40, blend_hand=nn_blend)
            self.value_fn = self._make_value_fn()
        else:
            self.policy = policy or Policy(seed)
        self.name = name or ('NN' if net is not None else
                             'KnifeMCTS-%s' % ('on' if knife_aware else 'off'))
        self.last_info = {}

    def _make_value_fn(self):
        """返回 fn(st, node) -> 黑方视角分值（用于 MCTS 叶子）。"""
        from .board import BLACK as B
        from .eval import evaluate as hand_eval
        pol = self.policy
        hyb = self._hybrid
        komi = self.komi

        def fn(st, node):
            ck = bool(getattr(node, 'knife', False))
            pd = bool(getattr(node, 'pending', False))
            v_nn, _sc = pol.value(st, ck, pd)
            kn = {B: node.kb, 3 - B: node.kw}
            hot = 0.0
            vh = hand_eval(st.pos, node.to_move, komi, kn, pd, hot,
                           knife_w=self.knife_w, knife_hot=self.knife_hot)
            if node.to_move == B:
                vh_own = vh
            else:
                vh_own = -vh
            return hyb.mix(v_nn, vh_own)
        return fn

    # ------------------------------------------------------------------
    def _mk_search(self, st, gs, seed):
        """建一个搜索器。

        有网络时用 `BatchMCTS`：把一批叶子攒起来一次前向，实测
        2125 pps vs 串行 `MCTS` 的 338 pps（6.3×）。串行版每手都要
        等一次 6 ms 的 GPU 往返，几乎全部时间都在等卡。
        没有网络时批量没有收益（无前向可攒），仍用串行 `MCTS`。
        """
        if self.net is not None and self.batch > 0:
            from .batch import BatchMCTS
            return BatchMCTS(
                net=self.net, batch=self.batch, topk=self.topk,
                virtual_loss=self.virtual_loss, blend_hand=self.nn_blend,
                value_alpha=self.value_alpha,
                root_noise=self.root_noise, noise_frac=self.noise_frac,
                policy=self.policy, c_puct=self.c_puct, komi=self.komi,
                mode=self.mode, seed=seed, robust=self.robust,
                knife_aware=self.knife_aware, window=gs.window,
                knife_w=self.knife_w, knife_hot=self.knife_hot)
        return MCTS(policy=self.policy, c_puct=self.c_puct, komi=self.komi,
                    mode=self.mode, seed=seed, robust=self.robust,
                    knife_aware=self.knife_aware, window=gs.window,
                    knife_w=self.knife_w, knife_hot=self.knife_hot,
                    value_fn=self.value_fn)

    def think(self, gs, playouts=None, time_limit=None, verbose=False):
        """返回本回合要下的着手列表（飞刀回合返回两手）。

        时间模式下对局双方会变强：批量版每批 64 条路径，在批边界检查
        时间，而一批只花 2–3 ms，所以时间误差很小（<5 ms）。串行版
        每 16 playout 才检查一次，单次检查点之间可能已经超时。
        """
        st = to_sstate(gs)
        n = self.playouts if playouts is None else playouts
        tl = self.time_limit if time_limit is None else time_limit
        seed = (self.seed or 0) * 7919 + gs.move_number * 31 + gs.to_move
        eng = self._mk_search(st, gs, seed)
        eng.set_root(st, cur_knife=gs.cur_knife,
                     pending=gs.pending_second)
        t0 = time.perf_counter()
        eng.run(playouts=n, time_limit=tl)
        dt = time.perf_counter() - t0

        node = eng.best(temperature=self.temperature)
        if node is None or node.move < 0:
            seq = [None]
        else:
            seq = [node.move]
            # 飞刀回合：从最佳子节点的后续里取第二手
            if node.pending and node.children:
                n2 = max(node.children, key=lambda c: c.N)
                if n2.N > 0 and n2.move >= 0:
                    seq.append(n2.move)
                else:
                    seq.append(self._fallback_second(gs, node.move))
            # 兜底：如果是飞刀回合但搜索没展开第二手，用战术兜底
            if gs.cur_knife and len(seq) < 2:
                seq.append(self._fallback_second(gs, seq[0]))

        dist = eng.distribution(topk=8)
        self.last_info = {
            'playouts': eng.root.N,
            'nodes': eng.nodes,
            'time': dt,
            'pps': (eng.root.N / dt) if dt > 0 else 0.0,
            'score_lead': eng.root.q(),
            'dist': dist,
            'pv': eng.pv(6),
            'knife_p': eng.knife_p(eng.root),
            'knives_left': dict(gs.knives_left),
            'seq': seq,
        }
        if self.resign_threshold is not None:
            from .board import score_with_dead
            bb, ww, _dead = score_with_dead(gs.board.b, gs.komi)
            my = bb if gs.to_move == BLACK else ww
            opp = ww if gs.to_move == BLACK else bb
            behind = opp - my
            # 两个必要条件，避免误判：
            #   1) 本方已无飞刀 —— 手里还握着刀就有翻盘手段，不能投。
            #   2) 盘面真实目差（含死子清理）超过阈值 —— 不用搜索估值，
            #      因为实测根节点 q 对胜负的相关只有 r=-0.31（AUC 0.68），
            #      而 score_with_dead 是确定性的面积计数。
            no_knife = gs.knives_left[gs.to_move] <= 0
            settled = gs.move_number >= 45
            if no_knife and settled and behind >= abs(self.resign_threshold):
                self._resign_run += 1
            else:
                self._resign_run = 0
            if self._resign_run >= max(1, self.resign_streak):
                self.last_info['seq'] = []
                self.last_info['resign'] = True
                self.last_info['behind'] = behind
                if verbose:
                    print('  [%s] 认输（落后 %.1f 目，连续 %d 手）'
                          % (self.name, behind, self._resign_run))
                return []
        if verbose:
            self._print_info(gs)
        return seq

    def _fallback_second(self, gs, first):
        """飞刀回合第二手的兜底：在第一手之后的**合法**点里选先验最高者。"""
        st = to_sstate(gs)
        rec1 = None
        if first is not None:
            rec1 = st.make(first)
            if rec1 is None:
                return None
        cands = self.policy.candidates(st, topk=40)
        pick = None
        for pr, mv in cands:
            rec = st.make(mv)
            if rec is None:
                continue
            st.unmake(rec)
            pick = mv
            break
        if rec1 is not None:
            st.unmake(rec1)
        return pick

    def _print_info(self, gs):
        i = self.last_info
        print('  [%s] %d playouts / %.2fs = %.0f pps | 领先 %.1f 目 | 飞刀概率 %.0f%%'
              % (self.name, i['playouts'], i['time'], i['pps'],
                 i['score_lead'], 100 * i['knife_p']))
        if i['dist']:
            parts = []
            for mv, p, q, n in i['dist'][:5]:
                from .board import sgf_coord
                if mv < 0:
                    parts.append('pass %.0f%%' % (100 * p))
                else:
                    parts.append('%s %.0f%%(%.1f)' % (sgf_coord(mv), 100 * p, q))
            print('    候选: ' + '  '.join(parts))


class Match:
    """跑一整局，返回结果与 SGF。"""

    def __init__(self, black, white, komi=6.5, mode='hidden', seed=None,
                 max_moves=400, verbose=True, on_move=None,
                 resign_threshold=None):
        self.black = black
        self.white = white
        self.komi = komi
        self.mode = mode
        self.seed = seed
        self.max_moves = max_moves
        self.verbose = verbose
        self.on_move = on_move
        self.gs = None
        # 只改还没显式设定过的 agent，避免覆盖调用方的选择
        if resign_threshold is not None:
            for ag in (black, white):
                if getattr(ag, 'resign_threshold', None) is None:
                    ag.resign_threshold = resign_threshold

    def run(self):
        gs = GameState(komi=self.komi, mode=self.mode, seed=self.seed,
                       max_stones=self.max_moves)
        self.gs = gs
        while gs.result is None:
            agent = self.black if gs.to_move == BLACK else self.white
            seq = agent.think(gs, verbose=self.verbose)
            if not seq:
                # 空序列 = 认输
                self._resign(gs)
                break
            for mv in seq:
                if gs.result is not None:
                    break
                if mv is not None and gs.board.b[mv] != EMPTY:
                    # 已被占（飞刀第二手重复），改弃手
                    mv = None
                try:
                    gs.play(mv)
                except IllegalMove:
                    gs.play(None)
                if self.on_move:
                    self.on_move(gs, mv)
            if self.verbose:
                from .board import to_ascii
                print(to_ascii(gs.board))
                print('--- move %d, 下一手 %s, 飞刀 B%d W%d ---'
                      % (gs.move_number,
                         'B' if gs.to_move == BLACK else 'W',
                         gs.knives_left[BLACK], gs.knives_left[WHITE]))
            if gs.move_number > self.max_moves:
                break
        return gs

    def _resign(self, gs):
        """把认输写进 gs.result，字段与 score_result 保持一致。"""
        from .board import score_with_dead
        bb, ww, dead = score_with_dead(gs.board.b, gs.komi)
        loser = gs.to_move
        winner = WHITE if loser == BLACK else BLACK
        gs.result = {'black': bb, 'white': ww, 'winner': winner,
                     'diff': abs(bb - ww), 'komi': gs.komi,
                     'dead': len(dead), 'resign': True,
                     'resigned': 'B' if loser == BLACK else 'W'}
        if self.verbose:
            print('--- 认输：%s 投子（盘面 B%.1f W%.1f）'
                  % ('B' if loser == BLACK else 'W', bb, ww))
        return gs.result

    def sgf(self):
        gs = self.gs
        from .board import sgf_coord
        hdr = ('(;GM[1]FF[4]SZ[9]KM[%.1f]RU[Chinese-FlyKnife]'
               'PB[%s]PW[%s]C[九路飞刀：第11-40手随机发刀，每方2把]'
               % (gs.komi, self.black.name, self.white.name))
        body = []
        cur = BLACK
        for color, mv in gs.moves:
            if mv is None:
                body.append(';%s[]' % ('B' if color == BLACK else 'W'))
            else:
                body.append(';%s[%s]' % ('B' if color == BLACK else 'W',
                                         sgf_coord(mv).lower()))
        res = gs.result
        if res:
            if res.get('resign'):
                hdr += 'RE[%s+R]' % res['resigned']
            else:
                w = 'B' if res['winner'] == BLACK else ('W' if res['winner'] == WHITE else '0')
                hdr += 'RE[%s+%.1f]' % (w, res['diff']) if w != '0' else 'RE[0]'
        return hdr + ''.join(body) + ')'
