"""飞刀估值权重 W.knife 的对打扫描。

背景：`tools/calib_knife_value.py` 测出"一把飞刀 ≈ 1 目"（自由补一手的
估值增量中位数），但把它当 W.knife 用反而更弱（1.5 vs 7.5 → 36.7%）。
说明"自由补一手的收益"和"飞刀储备在评估函数里的势能"不是同一个量：
后者影响的是搜索在整个窗口内对"保留飞刀 / 抢飞刀时机"的偏好强度。

这里直接用对打来定标，而不是用估值增量代理。

用法：
    python tools/knife_sweep.py --games 40 --playouts 200
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(a_kw, b_kw, games, playouts, procs, tag):
    out = os.path.join(ROOT, 'data', 'sweep_%s.log' % tag)
    cmd = [sys.executable, '-u', os.path.join(HERE, 'duel_mp.py'),
           '--games', str(games), '--pa', str(playouts),
           '--pb', str(playouts), '--procs', str(procs),
           '--a-knife-w', str(a_kw), '--b-knife-w', str(b_kw),
           '--quiet']
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    with open(out, 'w', encoding='utf-8') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    lines = open(out, encoding='utf-8', errors='replace').read().splitlines()
    keep = [ln for ln in lines if ('平均目差' in ln or '胜率' in ln
                                   or '显著' in ln)]
    print('--- A(kw=%s) vs B(kw=%s) ---' % (a_kw, b_kw))
    for ln in keep:
        print('  ' + ln.strip())
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=40)
    ap.add_argument('--playouts', type=int, default=200)
    ap.add_argument('--procs', type=int, default=10)
    a = ap.parse_args()

    base = 7.5
    for kw in (2.0, 4.0, 12.0, 20.0):
        run(base, kw, a.games, a.playouts, a.procs,
            '%s_vs_%s' % (base, kw))
    return 0


if __name__ == '__main__':
    sys.exit(main())
