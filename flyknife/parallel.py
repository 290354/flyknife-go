"""多进程根并行搜索（12 核加速，纯标准库 multiprocessing）。

原理：把 N 次模拟切成 W 份，每个工作进程在**同一根局面**上独立跑
MCTS（各自维护自己的树），最后按着手合并子节点的 N / Wsum。
这是 KataGo 的 root-parallel 思路的极简版：没有虚拟损失也能合并，
因为合并的是统计量而不是进行中的搜索路径；代价是各进程重复展开根节点。

在 12 核机器上，思考时间不变的情况下 pps 提升 5-9 倍。
"""
import multiprocessing as mp
import os

from .board import BLACK, WHITE, to_idx
from .policy import Policy
from .search import MCTS
from .state import SState
from .eval import Pos


def _snapshot(gs):
    stones = []
    b = gs.board.b
    from .board import POINTS
    for i in POINTS:
        if b[i] != 0:
            stones.append((i, b[i]))
    return {
        'stones': stones,
        'to_move': gs.to_move,
        'passes': gs.passes,
        'move_no': gs.move_number,
        'kb': gs.knives_left[BLACK],
        'kw': gs.knives_left[WHITE],
        'cur_knife': gs.cur_knife,
        'pending': gs.pending_second,
    }


def _build(snap):
    pos = Pos()
    for idx, c in snap['stones']:
        pos.make(idx, c)
    st = SState(pos)
    st.to_move = snap['to_move']
    st.passes = snap['passes']
    st.move_no = snap['move_no']
    st.kb = snap['kb']
    st.kw = snap['kw']
    st.cur_knife = snap['cur_knife']
    st.pending = snap['pending']
    st.hist = {pos.zob}
    return st


_W = {}


def _worker_init(cfg):
    _W['cfg'] = cfg
    _W['policy'] = Policy(cfg.get('seed'))
    if cfg.get('weights_path'):
        try:
            _W['policy'].load(cfg['weights_path'])
        except Exception:
            pass


def _worker_run(args):
    snap, playouts, seed = args
    cfg = _W['cfg']
    st = _build(snap)
    eng = MCTS(policy=_W['policy'], c_puct=cfg.get('c_puct', 1.35),
               komi=cfg.get('komi', 6.5), mode=cfg.get('mode', 'hidden'),
               seed=seed, robust=cfg.get('robust', 1.0),
               knife_aware=cfg.get('knife_aware', True),
               window=cfg.get('window', (11, 40)))
    eng.set_root(st, cur_knife=snap['cur_knife'], pending=snap['pending'])
    eng.run(playouts=playouts)
    out = []
    for ch in eng.root.children:
        # 飞刀支：一并导出“第二手”的统计（它才是真正的下一手）
        sec = []
        if ch.pending and ch.children:
            for g in ch.children:
                if g.N > 0:
                    sec.append((g.move, g.N, g.Wsum))
            sec.sort(key=lambda t: t[1], reverse=True)
            sec = sec[:6]
        out.append((ch.move, ch.N, ch.Wsum, ch.amaf_N, ch.amaf_W, ch.prior,
                    ch.to_move, ch.pending, sec))
    return out, eng.root.N


class ParallelAgent:
    """与 Agent 同接口（think / last_info），内部按核数并行。"""

    def __init__(self, playouts=2000, workers=None, mode='hidden',
                 knife_aware=True, robust=1.0, c_puct=1.35, komi=6.5,
                 weights_path=None, temperature=0.0, seed=None,
                 name=None, time_limit=None):
        self.playouts = playouts
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.mode = mode
        self.knife_aware = knife_aware
        self.robust = robust
        self.c_puct = c_puct
        self.komi = komi
        self.weights_path = weights_path
        self.temperature = temperature
        self.seed = seed or 1
        self.name = name or 'KnifePar%s' % ('-on' if knife_aware else '-off')
        self.last_info = {}
        self._pool = None

    def _get_pool(self):
        if self._pool is None:
            cfg = {'c_puct': self.c_puct, 'komi': self.komi,
                   'mode': self.mode, 'robust': self.robust,
                   'knife_aware': self.knife_aware,
                   'window': (11, 40), 'seed': self.seed,
                   'weights_path': self.weights_path}
            self._pool = mp.Pool(self.workers, initializer=_worker_init,
                                 initargs=(cfg,))
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def think(self, gs, playouts=None, verbose=False):
        import time
        n = playouts or self.playouts
        w = self.workers
        snap = _snapshot(gs)
        base = n // w
        rem = n - base * w
        jobs = []
        for k in range(w):
            jobs.append((snap, base + (1 if k < rem else 0),
                         self.seed * 7919 + gs.move_number * 31 + k))
        t0 = time.perf_counter()
        pool = self._get_pool()
        results = pool.map(_worker_run, jobs)
        dt = time.perf_counter() - t0

        agg = {}
        total = 0
        sec_agg = {}
        for out, rn in results:
            total += rn
            for (mv, N, Ws, aN, aW, prior, tm, pend, sec) in out:
                # 关键：按 (着手, 行棋方, 是否飞刀续走) 聚合，
                # 否则“发刀/不发刀”两支会被错混（视角与先验都不同）
                k = (mv, tm, pend)
                e = agg.get(k)
                if e is None:
                    agg[k] = [N, Ws, aN, aW, prior, tm, pend]
                else:
                    e[0] += N
                    e[1] += Ws
                    e[2] += aN
                    e[3] += aW
                if sec:
                    d = sec_agg.setdefault(k, {})
                    for (m2, n2, w2) in sec:
                        r = d.get(m2)
                        if r is None:
                            d[m2] = [n2, w2]
                        else:
                            r[0] += n2
                            r[1] += w2
        items = sorted(agg.items(), key=lambda kv: kv[1][0], reverse=True)
        best_key = items[0][0] if items else None
        best_mv = best_key[0] if best_key else None
        seq = [best_mv if best_mv is not None and best_mv >= 0 else None]
        # 飞刀回合：第二手从同一支的孙节点统计里取
        if best_key is not None and best_key[2] and best_key in sec_agg:
            cand = sorted(sec_agg[best_key].items(), key=lambda kv: kv[1][0],
                          reverse=True)
            if cand and cand[0][0] >= 0 and cand[0][0] != best_mv:
                seq.append(cand[0][0])
        if gs.cur_knife and len(seq) < 2:
            seq.append(self._second(gs, seq[0]))
        dist = []
        for (mv, tm, pend), e in items[:10]:
            q = e[1] / e[0] if e[0] else 0.0
            # 统一到黑视角便于展示
            if tm == WHITE:
                q = -q
            dist.append((mv, e[0] / max(1, total), q, e[0]))
        self.last_info = {'playouts': total, 'time': dt,
                          'pps': total / dt if dt > 0 else 0.0,
                          'dist': dist, 'workers': w,
                          'seq': seq,
                          'knives_left': dict(gs.knives_left)}
        if verbose:
            self._print(gs)
        return seq

    def _second(self, gs, first):
        from .engine import to_sstate
        st = to_sstate(gs)
        if first is not None:
            rec = st.make(first)
            if rec is None:
                return None
        pol = Policy(self.seed)
        if self.weights_path:
            try:
                pol.load(self.weights_path)
            except Exception:
                pass
        c = pol.candidates(st, topk=12)
        return c[0][1] if c else None

    def _print(self, gs):
        i = self.last_info
        print('  [%s] %d playouts / %.2fs = %.0f pps (%d 进程)'
              % (self.name, i['playouts'], i['time'], i['pps'], i['workers']))
        from .board import sgf_coord
        parts = []
        for mv, p, q, n in i['dist'][:5]:
            if mv < 0:
                parts.append('pass %.0f%%' % (100 * p))
            else:
                parts.append('%s %.0f%%(%.1f)' % (sgf_coord(mv), 100 * p, q))
        if parts:
            print('    候选: ' + '  '.join(parts))
