"""自对弈数据生成（NN 训练用）。

与 `selfplay.py` 的区别：
  * 旧的只收集 3×3 模式计数（供手写策略表），这里收集**完整局面特征**
    与 **MCTS 访问分布**，可直接做 AlphaZero 式监督蒸馏。
  * 每个**单步**都做一次搜索（含飞刀回合的第二手），所以数据分布与
    推理时的搜索完全一致——飞刀第二手的策略目标也是真实搜索出来的，
    而不是从父节点子分支里捡的。
  * 目标三元组：`pi`（访问分布，82 维含 pass）/ `z`（胜负，己方视角）/
    `score`（终局目差，己方视角，辅助回归）。

用法：
    python -m flyknife.nndata --games 200 --playouts 200 --out data/nn1
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from .board import BLACK, COMPACT, EMPTY, POINTS, WHITE
from .engine import to_sstate
from .nn import PASS_MOVE, encode
from .nnpolicy import _hotness
from .policy import Policy
from .rules import GameState, IllegalMove
from .search import MCTS


def _pi_from_search(eng, st=None, temperature=0.0):
    """把搜索的访问分布转成 82 维策略目标。

    注意两套索引：
      * 引擎着手 = padded 索引（board.to_idx，12..108）
      * 策略目标 = 紧凑索引（board.COMPACT，0..80）+ 81=pass
    直接混用会写越界（曾报 index 84 out of bounds for size 82）。
    """
    pi = np.zeros(82, dtype=np.float32)
    rows = eng.move_stats()
    tot = 0.0
    for mv, n, _q in rows:
        if n <= 0:
            continue
        k = PASS_MOVE if mv < 0 else COMPACT[mv]
        pi[k] += n
        tot += n
    if tot <= 0:
        pi[PASS_MOVE] = 1.0
        return pi
    return pi / tot


def _pick(eng, temperature):
    node = eng.best(temperature=temperature)
    if node is None:
        return None
    return node.move


def play_game(args):
    """跑一局，返回样本列表。args 为 dict（Windows spawn 需可 pickle）。"""
    (seed, playouts, mode, komi, temp, robust, knife_aware,
     wpath, netpath, nn_blend, value_alpha, max_moves, device) = args[:13]
    # 第 14/15 项是可选的自对弈探索参数（旧调用方只传 13 项也能跑）
    root_noise = args[13] if len(args) > 13 else 0.0
    noise_frac = args[14] if len(args) > 14 else 0.25
    pol = None
    net = None
    if netpath:
        import torch
        if device == 'cuda':
            # GPU 推理：单次 6ms vs CPU 21ms。每个 worker 一个 CUDA context
            # （实测 4 worker 共占 1.1GB，6GB 卡安全）。线程锁到 1，
            # 避免 torch CPU 线程和 CUDA 调度互抢。
            torch.set_num_threads(1)
        else:
            torch.set_num_threads(2)
        from .nn import Net
        net = Net.load(netpath, device=device)
    if wpath and not net:
        pol = Policy(seed)
        try:
            pol.load(wpath)
        except Exception:
            pass
    from .engine import Agent
    agent = Agent(playouts=playouts, seed=seed, mode=mode, policy=pol,
                  knife_aware=knife_aware, robust=robust, komi=komi,
                  temperature=temp, net=net, nn_blend=nn_blend,
                  value_alpha=value_alpha, root_noise=root_noise,
                  noise_frac=noise_frac)
    gs = GameState(komi=komi, mode=mode, seed=seed, max_stones=max_moves)
    samples = []

    def record(st, eng, ck, pd):
        f = encode(st.pos, st.to_move, gs.komi, st.kb, st.kw, st.move_no,
                   ck, pd, _hotness(st.pos))
        samples.append({'feats': f.astype(np.float16),
                        'pi': _pi_from_search(eng).astype(np.float16),
                        'to_move': st.to_move,
                        'ply': len(samples)})

    guard = 0
    resign_run = {BLACK: 0, WHITE: 0}   # 按方计数！单方计数器会被
    # 对手回合重置，永远凑不到 2 次连续（实测 164 手 81:0 的局不投子）
    resign_thr = 30.0        # 与 Agent.resign_threshold 同口径
    while gs.result is None and guard < max_moves + 20:
        guard += 1
        st = to_sstate(gs)
        ck = bool(gs.cur_knife)
        pd = bool(gs.pending_second)
        eng = agent._mk_search(st, gs, (seed or 0) * 7919 + gs.move_number)
        eng.set_root(st, cur_knife=ck, pending=pd)
        eng.run(playouts=playouts)
        record(st, eng, ck, pd)
        mv = _pick(eng, temp)
        try:
            gs.play(mv)
        except IllegalMove:
            gs.play(None)
        # 认输截断：病理尾盘（一方 79 子、另一方 0 子还在填）会让
        # 标签变成 |score|≈60 的截断值，把 value/score 头教成"大目差
        # 是常态"。这里用 score_with_dead 的真实目差判定，条件与
        # Agent.think 一致：无飞刀 + 45 手后 + 落后超阈值。
        if gs.result is None and gs.move_number >= 45 \
                and gs.knives_left[gs.to_move] <= 0:
            from .board import score_with_dead as _swd
            _bb, _ww, _dead = _swd(gs.board.b, gs.komi)
            _me = gs.to_move
            _my = _bb if _me == BLACK else _ww
            _opp = _ww if _me == BLACK else _bb
            if _opp - _my >= resign_thr:
                resign_run[_me] += 1
            else:
                resign_run[_me] = 0
            if resign_run[_me] >= 2:
                gs.result = {'black': _bb, 'white': _ww,
                             'winner': 3 - _me,
                             'diff': abs(_bb - _ww), 'komi': gs.komi,
                             'dead': len(_dead), 'resign': True,
                             'resigned': 'B' if _me == BLACK else 'W'}

    res = gs.result or {'winner': 0, 'diff': 0.0, 'black': 0, 'white': 0}
    diff = res['black'] - res['white']          # 黑减白
    out = []
    for s in samples:
        me = s.pop('to_move')
        sign = 1.0 if me == BLACK else -1.0
        if res['winner'] == 0:
            z = float(np.tanh(diff / 8.0))
        else:
            z = 1.0 if res['winner'] == me else -1.0
        s['z'] = z
        s['score'] = float(np.clip(diff * sign, -60.0, 60.0))
        out.append(s)
    return {'seed': seed, 'samples': out, 'moves': gs.move_number,
            'result': res, 'knives': gs.knife_log}


def generate(n_games, playouts=200, mode='hidden', komi=6.5, temp=0.35,
             robust=1.0, knife_aware=True, workers=None, wpath=None,
             netpath=None, nn_blend=0.0, value_alpha=0.25, max_moves=300,
             seed0=0, out='data/nn1', verbose=True, device=None,
             root_noise=0.0, noise_frac=0.25):
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    if device is None:
        device = 'cpu'
    if netpath:
        # 带网络自对弈：GPU 下 worker 数受显存限制（每个 ~280MB），
        # CPU 下受核心数限制。默认取 4（实测 12 核 / 6GB 卡的最佳点）。
        workers = min(workers, 4 if device == 'cuda' else 6)
        workers = min(workers, 4)
    jobs = [dict(seed=seed0 + i, playouts=playouts, mode=mode, komi=komi,
                 temp=temp, robust=robust, knife_aware=knife_aware,
                 wpath=wpath, netpath=netpath, nn_blend=nn_blend,
                 value_alpha=value_alpha, max_moves=max_moves,
                 device=device, root_noise=root_noise,
                 noise_frac=noise_frac)
            for i in range(n_games)]
    # 用 tuple 传参，避免 spawn 下 dict 解包歧义
    keys = ('seed', 'playouts', 'mode', 'komi', 'temp', 'robust',
            'knife_aware', 'wpath', 'netpath', 'nn_blend', 'value_alpha',
            'max_moves', 'device', 'root_noise', 'noise_frac')
    tuples = [tuple(j[k] for k in keys) for j in jobs]

    t0 = time.perf_counter()
    all_samples = []
    stats = []
    done = 0
    with mp.Pool(workers) as pool:
        for r in pool.imap_unordered(play_game, tuples):
            all_samples.extend(r['samples'])
            stats.append({'seed': r['seed'], 'moves': r['moves'],
                          'result': r['result']})
            done += 1
            if verbose and (done % 10 == 0 or done == n_games):
                el = time.perf_counter() - t0
                print('  %d/%d 局 | %.0fs | %d 样本 | %.1f 局/分'
                      % (done, n_games, el, len(all_samples),
                         done / max(el / 60.0, 1e-9)), flush=True)
            # 增量落盘：长跑中途中断也不丢数据（每 40 局一次）
            if done % 40 == 0:
                os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
                save(out, all_samples)
                if verbose:
                    print('  [落盘] %s.npz  %d 样本'
                          % (out, len(all_samples)), flush=True)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    save(out, all_samples)
    return all_samples, stats


def save(path, samples):
    feats = np.stack([s['feats'] for s in samples]).astype(np.float16)
    pi = np.stack([s['pi'] for s in samples]).astype(np.float16)
    z = np.array([s['z'] for s in samples], dtype=np.float32)
    sc = np.array([s['score'] for s in samples], dtype=np.float32)
    np.savez_compressed(path + '.npz', feats=feats, pi=pi, z=z, score=sc)
    return path + '.npz'


def load(path):
    d = np.load(path)
    return {'feats': d['feats'].astype(np.float32),
            'pi': d['pi'].astype(np.float32),
            'z': d['z'].astype(np.float32),
            'score': d['score'].astype(np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=100)
    ap.add_argument('--playouts', type=int, default=200)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--komi', type=float, default=6.5)
    ap.add_argument('--temp', type=float, default=0.35)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--net', default=None)
    ap.add_argument('--nn-blend', type=float, default=0.0)
    ap.add_argument('--value-alpha', type=float, default=0.25)
    ap.add_argument('--max-moves', type=int, default=300)
    ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--out', default='data/nn1')
    ap.add_argument('--device', default=None, help='cuda / cpu（默认 cpu）')
    a = ap.parse_args()
    generate(a.games, a.playouts, a.mode, a.komi, a.temp,
             workers=a.workers, wpath=a.weights, netpath=a.net,
             nn_blend=a.nn_blend, value_alpha=a.value_alpha,
             max_moves=a.max_moves, seed0=a.seed0, out=a.out,
             device=a.device)


if __name__ == '__main__':
    main()
