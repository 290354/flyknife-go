"""搜索设置 A/B：同一网络下比较 playouts / batch / topk 的对打强度。

为什么要单独这个工具：README 里"策略头是短板"的诊断依赖
`nn_blend=0.3 + 200 playouts` 这套老配置。飞刀规则下每一手都要
搜索，搜索预算直接决定棋力上限，必须先用对打确定"每手该搜多少"，
再谈网络规模。

用法：
    python tools/duel_search.py --games 30 --procs 4 \
        --a-playouts 200 --b-playouts 800 --a-batch 64 --b-batch 64
"""
import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable

CHILD = r'''
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from flyknife.board import BLACK
from flyknife.engine import Agent
from flyknife.nn import Net
from flyknife.tournament import play_one

(s0, n, pa, pb, ba, bb, ta, tb, netp, blend, valpha, outdir) = sys.argv[1:13]
s0, n, pa, pb = int(s0), int(n), int(pa), int(pb)
ba, bb, ta, tb = int(ba), int(bb), int(ta), int(tb)
blend, valpha = float(blend), float(valpha)
net = Net.load(netp, device='cuda')
for i in range(n):
    seed = s0 + i
    path = os.path.join(outdir, 'g%06d.json' % seed)
    if os.path.exists(path):
        continue
    a_black = (seed % 2 == 0)
    A = Agent(playouts=pa, seed=seed * 13 + 1, mode='hidden', name='A', net=net,
              nn_blend=blend, value_alpha=valpha, batch=ba, topk=ta)
    B = Agent(playouts=pb, seed=seed * 13 + 2, mode='hidden', name='B', net=net,
              nn_blend=blend, value_alpha=valpha, batch=bb, topk=tb)
    black, white = (A, B) if a_black else (B, A)
    t = time.perf_counter()
    try:
        res, gs = play_one(black, white, seed, mode='hidden', komi=6.5)
    except Exception as ex:
        print('seed %d FAILED %r' % (seed, ex), flush=True); continue
    w = res['winner']
    who = 'draw' if w == 0 else ('A' if (w == BLACK) == a_black else 'B')
    rec = dict(seed=seed, a_black=a_black, winner=who, black=res.get('black'),
               white=res.get('white'), moves=gs.move_number,
               sec=round(time.perf_counter() - t, 1))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rec, f)
    print('  g%-4d A=%-1s -> %-4s  %d手 %.0fs' % (seed, 'B' if a_black else 'W',
          who, rec['moves'], rec['sec']), flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=30)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--seed0', type=int, default=80000)
    ap.add_argument('--net', default='data/v2_b10c128.pt')
    ap.add_argument('--blend', type=float, default=0.3)
    ap.add_argument('--value-alpha', type=float, default=1.0)
    ap.add_argument('--a-playouts', type=int, default=200)
    ap.add_argument('--b-playouts', type=int, default=800)
    ap.add_argument('--a-batch', type=int, default=64)
    ap.add_argument('--b-batch', type=int, default=64)
    ap.add_argument('--a-topk', type=int, default=48)
    ap.add_argument('--b-topk', type=int, default=48)
    ap.add_argument('--tag', default='search_ab')
    a = ap.parse_args()

    outdir = os.path.join('data', 'duel_' + a.tag)
    os.makedirs(outdir, exist_ok=True)
    script = os.path.join('data', '_duel_%s_child.py' % a.tag)
    with open(script, 'w', encoding='utf-8') as f:
        f.write(CHILD)
    per = (a.games + a.procs - 1) // a.procs
    procs = []
    for w in range(a.procs):
        s0 = a.seed0 + w * per
        log = open('data/%s_w%d.log' % (a.tag, w), 'w', encoding='utf-8')
        p = subprocess.Popen(
            [PY, script, str(s0), str(per), str(a.a_playouts),
             str(a.b_playouts), str(a.a_batch), str(a.b_batch),
             str(a.a_topk), str(a.b_topk), a.net, str(a.blend),
             str(a.value_alpha), outdir],
            stdout=log, stderr=subprocess.STDOUT)
        procs.append((p, log))
    t0 = time.perf_counter()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(15)
        n = len([f for f in os.listdir(outdir) if f.startswith('g')])
        print('  %d/%d 局  %.0fs' % (n, a.games, time.perf_counter() - t0),
              flush=True)
    for _, log in procs:
        log.close()
    print('完成 %.0fs' % (time.perf_counter() - t0))
    os.system('%s tools/duel_report.py %s' % (PY, outdir))


if __name__ == '__main__':
    main()
