"""剩余全部流程一条龙（无人值守）。

阶段（每一步都幂等：产物已存在就跳过）：

  A. 等 v2 的 640 局生成完 → 合并 → 训练 v2 → v2 vs nn1 对打
  B. 用 v2 权重生成 v3 数据（干净标签：blend 0.12 / 600p / 根噪声）
  C. 合并 v3 → 训练 v3 → v3 vs v2 对打
  D. 汇总所有对打结果到 data/summary.json

为什么要有这个脚本：v2 的 6 个生成进程会吃掉 ~7 GB 内存，v3 必须等它们
全部退出才能起（否则 OOM）。人盯着不现实，所以把"等待 → 接力"写成脚本。

用法：
    python tools/pipeline_all.py                     # 全跑
    python tools/pipeline_all.py --skip-v3           # 只跑到 v2
    python tools/pipeline_all.py --v3-games 400 --v3-playouts 600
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
LOG = os.path.join(ROOT, 'data', 'pipeline_all.log')


def log(msg):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def count(prefix):
    return len(glob.glob(os.path.join(ROOT, 'data', prefix + '_s*.npz')))


def run(cmd, timeout=None, show=8):
    log('$ ' + ' '.join(cmd))
    t = time.perf_counter()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    for ln in (p.stdout or '').strip().splitlines()[-show:]:
        log('  | ' + ln)
    if p.returncode != 0:
        log('  ! 退出码 %d' % p.returncode)
        for ln in (p.stderr or '').strip().splitlines()[-10:]:
            log('  ! ' + ln)
    log('  (%.0fs)' % (time.perf_counter() - t))
    return p


def free_gb():
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong),
                        ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong),
                        ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong),
                        ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong),
                        ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 1024 ** 3
    except Exception:
        return -1.0


def wait_games(prefix, target, need_free=3.0, poll=30):
    """等某前缀的数据攒够 target 局。

    额外要求空闲内存 >= need_free GB：生成进程自己会退出，但内存回收有
    滞后，脚本必须看到真实余量再往下走，否则下一步（训练/对打）会 OOM。
    """
    t0 = time.perf_counter()
    while True:
        n = count(prefix)
        fg = free_gb()
        if n >= target and fg >= need_free:
            log('数据齐了：%s %d 局，空闲 %.1f GB' % (prefix, n, fg))
            return n
        log('等待 %s 数据 %d/%d（空闲 %.1f GB，需 %.1f）...'
            % (prefix, n, target, fg, need_free))
        if time.perf_counter() - t0 > 6 * 3600:
            raise SystemExit('等待超时')
        time.sleep(poll)


def merge(prefix):
    dst = os.path.join(ROOT, 'data', prefix + '.npz')
    if os.path.exists(dst):
        log('已有 %s，跳过合并' % dst)
        return dst
    p = run([PY, 'merge_v2.py', 'data/' + prefix, 'data/' + prefix + '.npz'])
    if p.returncode != 0 or not os.path.exists(dst):
        raise SystemExit('合并 %s 失败' % prefix)
    return dst


def train(data_npz, out_pt, epochs, tag):
    if os.path.exists(out_pt):
        log('已有 %s，跳过训练' % out_pt)
        return out_pt
    p = run([PY, '-m', 'flyknife.nntrain', '--data', data_npz, '--out', out_pt,
             '--epochs', str(epochs), '--batch', '256', '--lr', '1e-3',
             '--blocks', '10', '--channels', '128', '--patience', '8'],
            show=12)
    if p.returncode != 0 or not os.path.exists(out_pt):
        raise SystemExit('训练 %s 失败' % tag)
    return out_pt


def duel(a, b, games, playouts, procs, tag):
    out = os.path.join(ROOT, 'data', 'duel_%s.json' % tag)
    if os.path.exists(out):
        log('已有对打结果 %s，跳过' % out)
    else:
        p = run([PY, 'tools/duel_nn_mp.py', '--a', a, '--b', b,
                 '--games', str(games), '--playouts', str(playouts),
                 '--procs', str(procs), '--tag', tag], show=10)
        if not os.path.exists(out):
            log('! 对打 %s 未产出结果' % tag)
            return None
    d = json.load(open(out, encoding='utf-8'))
    tot = max(1, d['win_a'] + d['win_b'])
    log('  >>> %s: A %d : %d B（和 %d）  A 胜率 %.1f%%  Wilson[%.1f, %.1f]'
        '  p=%.4f  %s'
        % (tag, d['win_a'], d['win_b'], d['draw'], 100.0 * d['win_a'] / tot,
           100 * d['lo'], 100 * d['hi'], d['p'],
           '显著' if d['p'] < 0.05 else '不显著'))
    return d


def gen(prefix, netpath, games, playouts, blend, noise, temp, workers,
        seed0):
    if count(prefix) >= games:
        log('%s 已有 %d 局，跳过生成' % (prefix, count(prefix)))
        return
    log('=== 生成 %s：%d 局 @ %dp，blend=%.2f，噪声=%.2f，%d worker ==='
        % (prefix, games, playouts, blend, noise, workers))
    cmd = [PY, 'gen_v3.py', '--net', netpath, '--games', str(games),
           '--playouts', str(playouts), '--blend', str(blend),
           '--noise', str(noise), '--temp', str(temp),
           '--workers', str(workers), '--seed0', str(seed0),
           '--tag', prefix]
    # gen_v3 自己是前台跑到底的，直接等它
    p = subprocess.run(cmd, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit('生成 %s 失败' % prefix)
    log('%s 生成结束，共 %d 局' % (prefix, count(prefix)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2-target', type=int, default=640)
    ap.add_argument('--v3-games', type=int, default=400)
    ap.add_argument('--v3-playouts', type=int, default=600)
    ap.add_argument('--v3-blend', type=float, default=0.12)
    ap.add_argument('--v3-workers', type=int, default=4)
    ap.add_argument('--v3-seed0', type=int, default=30000)
    ap.add_argument('--duel-games', type=int, default=40)
    ap.add_argument('--duel-playouts', type=int, default=200)
    ap.add_argument('--duel-procs', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--skip-v3', action='store_true')
    a = ap.parse_args()

    log('=== pipeline_all 启动 ===')

    # ---------- A. v2 ----------
    wait_games('v2', a.v2_target)
    v2npz = merge('v2')
    v2pt = train(v2npz, os.path.join(ROOT, 'data', 'v2_b10c128.pt'),
                 a.epochs, 'v2')
    nn1 = os.path.join(ROOT, 'data', 'nn1_b10c128.pt')
    d_v2 = duel(v2pt, nn1, a.duel_games, a.duel_playouts, a.duel_procs,
                'v2vsnn1')

    if a.skip_v3:
        log('=== 跳过 v3 ===')
        return 0

    # ---------- B. v3 数据（用 v2 权重当先验，干净标签）----------
    gen('v3', v2pt, a.v3_games, a.v3_playouts, a.v3_blend, 0.25, 0.5,
        a.v3_workers, a.v3_seed0)
    wait_games('v3', a.v3_games)
    v3npz = merge('v3')
    v3pt = train(v3npz, os.path.join(ROOT, 'data', 'v3_b10c128.pt'),
                 a.epochs, 'v3')
    d_v3 = duel(v3pt, v2pt, a.duel_games, a.duel_playouts, a.duel_procs,
                'v3vsv2')

    # ---------- D. 汇总 ----------
    summary = {'v2_vs_nn1': d_v2, 'v3_vs_v2': d_v3,
               'config': {'v3_games': a.v3_games,
                          'v3_playouts': a.v3_playouts,
                          'v3_blend': a.v3_blend,
                          'duel_games': a.duel_games,
                          'duel_playouts': a.duel_playouts}}
    with open(os.path.join(ROOT, 'data', 'summary.json'), 'w',
              encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    log('=== pipeline_all 完成，汇总写入 data/summary.json ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
