"""v2 → 训练 → 对打 → （可选）v3 全链路，无人值守、幂等。

为什么单独一个脚本：`tools/pipeline_all.py` 是围绕 640 局写的，而实际
只生成了 549 局（v2 生成进程在 05:05 收尾）。这里按"有多少用多少"跑，
并且把训练放到最前面——训练是唯一的长任务，早开始早结束。

阶段：
  A. 合并 data/v2_s*.npz -> data/v2.npz（已存在则跳过）
  B. 训练 data/v2.npz -> data/v2_b10c128.pt（b10c128 / 40 epoch）
  C. 对打 v2 vs nn1（40 局 200p，黑白各半，Wilson 区间）
  D. 若 v3 数据 >= --v3-min：合并 -> 训练 data/v3_b10c128.pt -> 对打 v3 vs v2

用法：
    python tools/pipeline_v2b.py --v3-min 120
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, 'data', 'pipeline_v2b.log')


def log(msg):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(cmd, show=6, env=None):
    log('$ ' + ' '.join(cmd))
    t = time.perf_counter()
    e = dict(os.environ)
    e['PYTHONIOENCODING'] = 'utf-8'
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env=e)
    for ln in (p.stdout or '').strip().splitlines()[-show:]:
        log('  | ' + ln)
    if p.returncode != 0:
        log('  ! rc=%d' % p.returncode)
        for ln in (p.stderr or '').strip().splitlines()[-12:]:
            log('  ! ' + ln)
    log('  (%.0fs)' % (time.perf_counter() - t))
    return p


def n_games(prefix):
    return len(glob.glob(os.path.join(ROOT, 'data', prefix + '_s*.npz')))


def merge(prefix):
    dst = os.path.join(ROOT, 'data', prefix + '.npz')
    if os.path.exists(dst) and os.path.getmtime(dst) > max(
            os.path.getmtime(f) for f in
            glob.glob(os.path.join(ROOT, 'data', prefix + '_s*.npz'))):
        log('合并已是最新：%s' % dst)
        return dst
    run([PY, 'merge_v2.py', 'data/' + prefix, 'data/' + prefix + '.npz'], show=2)
    return dst


def train(data_npz, out_pt, epochs=40):
    if os.path.exists(out_pt):
        log('权重已存在，跳过训练：%s' % out_pt)
        return
    run([PY, '-m', 'flyknife.nntrain', '--data', data_npz, '--out', out_pt,
         '--epochs', str(epochs), '--batch', '256', '--blocks', '10',
         '--channels', '128', '--device', 'cuda', '--log-every', '200'],
        show=10)


def duel(a, b, games, tag, playouts=200):
    out = os.path.join(ROOT, 'data', 'duel_' + tag)
    n = len(glob.glob(os.path.join(out, 'g*.json')))
    if n >= games:
        log('对打已完成 %d 局，跳过：%s' % (n, tag))
    else:
        run([PY, 'tools/duel_nn_mp.py', '--a', a, '--b', b,
             '--games', str(games), '--playouts', str(playouts),
             '--procs', '4', '--tag', tag], show=4)
    summ = os.path.join(out, 'summary.json')
    if os.path.exists(summ):
        log('  ' + open(summ, encoding='utf-8').read().replace('\n', ' ')[:300])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v3-min', type=int, default=120)
    ap.add_argument('--no-v3', action='store_true')
    ap.add_argument('--games', type=int, default=40)
    a = ap.parse_args()

    log('=== A 合并 v2（%d 局）' % n_games('v2'))
    v2 = merge('v2')

    log('=== B 训练 v2')
    train(v2, os.path.join(ROOT, 'data', 'v2_b10c128.pt'))

    log('=== C 对打 v2 vs nn1')
    duel('data/v2_b10c128.pt', 'data/nn1_b10c128.pt', a.games, 'nn1vnn2')

    if a.no_v3:
        return
    log('=== D 等 v3 数据（>= %d 局）' % a.v3_min)
    while n_games('v3') < a.v3_min:
        log('  v3 %d/%d' % (n_games('v3'), a.v3_min))
        time.sleep(120)
    v3 = merge('v3')
    train(v3, os.path.join(ROOT, 'data', 'v3_b10c128.pt'))
    duel('data/v3_b10c128.pt', 'data/v2_b10c128.pt', a.games, 'nn2vnn3')
    log('=== 全部完成')


if __name__ == '__main__':
    main()
