"""v2 闭环流水线：等数据 -> 合并 -> 训练 -> 与 nn1 对打验证。

这是「AlphaZero 式自对弈改进循环」的一次完整迭代：
  nn1 产数据（v2，640 局，带搜索蒸馏）
    -> 用 v2 训练 v2 网络
    -> v2 vs nn1 多进程对打（带显著性检验）
    -> 显著更强才接受，否则如实记录为负结果

用法（在 E:/workbuddy/flyknife-go 下）：
    python tools/pipeline_v2.py                # 等 640 局齐了自动往下走
    python tools/pipeline_v2.py --wait 0       # 不等，立即开始
    python tools/pipeline_v2.py --skip-train   # 只做合并 + 对打

日志写到 data/pipeline_v2.log。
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
LOG = os.path.join(ROOT, 'data', 'pipeline_v2.log')


def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def count(prefix):
    return len(glob.glob(os.path.join(ROOT, 'data', prefix + '_s*.npz')))


def run(cmd, timeout=None):
    log('$ ' + ' '.join(cmd))
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    dt = time.perf_counter() - t
    tail = (p.stdout or '').strip().splitlines()[-6:]
    for ln in tail:
        log('  | ' + ln)
    if p.returncode != 0:
        log('  ! 退出码 %d' % p.returncode)
        for ln in (p.stderr or '').strip().splitlines()[-8:]:
            log('  ! ' + ln)
    log('  (%.0fs)' % dt)
    return p


def wait_for(target, poll=30):
    while True:
        n = count('v2')
        if n >= target:
            log('数据齐了：%d 局' % n)
            return n
        log('等待数据 %d/%d ...' % (n, target))
        time.sleep(poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=640)
    ap.add_argument('--wait', type=int, default=1)
    ap.add_argument('--skip-train', action='store_true')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--playouts', type=int, default=200)
    ap.add_argument('--procs', type=int, default=4)
    a = ap.parse_args()

    os.makedirs(os.path.join(ROOT, 'data'), exist_ok=True)
    log('=== pipeline_v2 启动 ===')

    if a.wait:
        wait_for(a.target)

    merged = os.path.join(ROOT, 'data', 'v2.npz')
    if not os.path.exists(merged):
        p = run([PY, 'merge_v2.py', 'data/v2', merged])
        if p.returncode != 0:
            log('合并失败，退出')
            return 1
    else:
        log('已有合并集 %s，跳过' % merged)

    net2 = os.path.join(ROOT, 'data', 'v2_b10c128.pt')
    if not a.skip_train:
        p = run([PY, '-m', 'flyknife.nntrain', '--data', merged, '--out', net2,
                 '--epochs', str(a.epochs), '--batch', '256', '--lr', '1e-3',
                 '--blocks', '10', '--channels', '128', '--patience', '8'])
        if p.returncode != 0 or not os.path.exists(net2):
            log('训练失败，退出')
            return 1
    if not os.path.exists(net2):
        log('缺少 %s，退出' % net2)
        return 1

    net1 = os.path.join(ROOT, 'data', 'nn1_b10c128.pt')
    tag = 'v2vsnn1'
    p = run([PY, 'tools/duel_nn_mp.py', '--a', net2, '--b', net1,
             '--games', str(a.games), '--playouts', str(a.playouts),
             '--procs', str(a.procs), '--tag', tag])
    out = os.path.join(ROOT, 'data', 'duel_%s.json' % tag)
    if os.path.exists(out):
        d = json.load(open(out, encoding='utf-8'))
        log('=== 结论：v2 %d : %d nn1（和 %d），v2 胜率 %.1f%%，p=%.4f ==='
            % (d['win_a'], d['win_b'], d['draw'],
               100.0 * d['win_a'] / max(1, d['win_a'] + d['win_b']), d['p']))
    log('=== pipeline_v2 完成 ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
