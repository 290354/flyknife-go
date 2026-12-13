"""通用自对弈数据生成器（参数化版 gen_v9）。

旧脚本 `_scratch/gen_v9.py` 把网络、局数、种子、playouts 全写成模块常量，
每换一代数据就得复制一份改常量。这里收敛成一个工具，供闭环反复调用。

    python tools/gen_data.py --net data/nn7_b10c128.pt --out data/v9 \
        --games 240 --seed0 80000 --procs 6 --playouts 400

要点（都是踩过的坑）：
  * Windows 下 `mp.Pool` 会 WinError 87，所以用 Popen 拉独立进程，
    一个进程串行跑多局、模型只加载一次。
  * 断点续跑：已存在的 npz 直接跳过，所以同一个 --out 重复跑是幂等的。
  * `batch=64 topk=48` 是实测最快的批量搜索配置（见 README 5.4）。
  * 数据是**认输截断**的：`nndata.play_game` 在落后 ≥ resign_thr 连续两次时
    直接写 resign，终局 score 是删失值。合并时不要按 |score| 丢局，
    用 `tools/build_dataset.py --clamp 30` 裁标签。
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KEYS = ('seed', 'playouts', 'mode', 'komi', 'temp', 'robust', 'knife_aware',
        'wpath', 'netpath', 'nn_blend', 'value_alpha', 'max_moves', 'device',
        'root_noise', 'noise_frac')

WORKER = r'''
import os, sys, time
sys.path.insert(0, os.getcwd())
import flyknife.engine as E
_o = E.Agent.__init__
def _p(self, *a, **k):
    k['batch'] = BATCH; k['topk'] = TOPK; _o(self, *a, **k)
E.Agent.__init__ = _p
from flyknife.nndata import play_game, save

NETP, OUT, DEVICE = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = [int(x) for x in sys.argv[4].split(',')]
KEYS = %(keys)r
BATCH = %(batch)d
TOPK = %(topk)d
CFG = %(cfg)r

for seed in seeds:
    p = '%%s_s%%05d' %% (OUT, seed)
    if os.path.exists(p + '.npz'):
        continue
    args = dict(CFG)
    args['seed'] = seed
    args['device'] = DEVICE
    t = time.time()
    try:
        r = play_game(tuple(args[k] for k in KEYS))
    except Exception as ex:
        print('seed %%d FAILED %%r' %% (seed, ex), flush=True)
        continue
    save(p, r['samples'])
    print('seed %%5d %%3d moves %%3d 样本  %%.0fs' %%
          (seed, r['moves'], len(r['samples']), time.time() - t), flush=True)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', required=True, help='自对弈用的网络 .pt')
    ap.add_argument('--out', required=True, help='输出前缀，如 data/v9')
    ap.add_argument('--games', type=int, default=240)
    ap.add_argument('--seed0', type=int, default=80000)
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--playouts', type=int, default=400)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--topk', type=int, default=48)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--komi', type=float, default=6.5)
    ap.add_argument('--temp', type=float, default=0.5)
    ap.add_argument('--nn-blend', type=float, default=0.12)
    ap.add_argument('--value-alpha', type=float, default=1.0)
    ap.add_argument('--root-noise', type=float, default=0.25)
    ap.add_argument('--noise-frac', type=float, default=0.25)
    ap.add_argument('--max-moves', type=int, default=300)
    ap.add_argument('--mode', default='hidden')
    ap.add_argument('--robust', type=float, default=1.0)
    ap.add_argument('--poll', type=int, default=15)
    a = ap.parse_args()

    os.chdir(ROOT)
    os.makedirs('data', exist_ok=True)
    outdir = os.path.dirname(a.out) or '.'
    os.makedirs(outdir, exist_ok=True)

    cfg = dict(playouts=a.playouts, mode=a.mode, komi=a.komi, temp=a.temp,
               robust=a.robust, knife_aware=True, wpath=None,
               netpath=a.net, nn_blend=a.nn_blend,
               value_alpha=a.value_alpha, max_moves=a.max_moves,
               root_noise=a.root_noise, noise_frac=a.noise_frac)
    src = WORKER % dict(keys=KEYS, batch=a.batch, topk=a.topk, cfg=cfg)
    script = 'data/_gen_worker.py'
    with open(script, 'w', encoding='utf-8') as f:
        f.write(src)

    seeds = [a.seed0 + i for i in range(a.games)]
    chunks = [seeds[i::a.procs] for i in range(a.procs)]
    procs, logs = [], []
    for w, ch in enumerate(chunks):
        if not ch:
            continue
        lf = open('data/gen_w%d.log' % w, 'a', encoding='utf-8')
        p = subprocess.Popen(
            [sys.executable, script, a.net, a.out, a.device,
             ','.join(map(str, ch))],
            stdout=lf, stderr=subprocess.STDOUT)
        procs.append(p)
        logs.append(lf)

    prefix = os.path.basename(a.out) + '_s'
    d = os.path.dirname(a.out) or '.'

    def done():
        return len([f for f in os.listdir(d)
                    if f.startswith(prefix) and f.endswith('.npz')])

    t0 = time.time()
    print('目标 %d 局，%d 进程，起点已有 %d 局'
          % (a.games, len(procs), done()), flush=True)
    while any(p.poll() is None for p in procs):
        time.sleep(a.poll)
        print('  %d/%d 局  %.0fs' % (done(), a.games, time.time() - t0),
              flush=True)
    for lf in logs:
        lf.close()
    n = done()
    dt = time.time() - t0
    print('done %d/%d 局 %.0fs (%.1f 局/分)' % (n, a.games, dt, n / max(1e-9, dt) * 60),
          flush=True)
    return 0 if n >= a.games else 1


if __name__ == '__main__':
    sys.exit(main())
