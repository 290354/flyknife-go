"""v3 闭环：用当前最强网络生成一代新数据 -> 训练 -> 对打 -> 显著才接受。

这是 README 里「指标变好不等于棋力变强」那条教训的工程化落地：
整条链路只有最后一关算数——**同源对打 + 二项检验**。前面每一步都可能
变好而棋力不变（v9 就是这样：所有同源指标都优于 nn7，140 局对打
43.6%，p=0.15 不显著）。

阶段（幂等，中断重跑会跳过已完成的产物）：
  A. 数据：tools/gen_data.py 用 --net 自对弈 --games 局
  B. 合并：tools/build_dataset.py --clamp 30（认输截断标签裁剪，不丢局）
  C. 训练：flyknife.nntrain
  D. 对打：tools/duel_nn_mp.py 新网络 vs 基线网络，n 局
  E. 判定：胜率 > 50% 且二项 p < --alpha 才标记 ACCEPT，否则 REJECT
     判定结果写 data/pipeline_v3_verdict.json，不自动删除任何权重
     （负结果同样要留档，这是项目一贯的做法）

用法：
    python tools/pipeline_v3.py --net data/nn7_b10c128.pt \\
        --tag v10 --games 240 --seed0 90000 \\
        --blocks 10 --channels 128 --epochs 30

    # 只重跑判定，不重新生成/训练
    python tools/pipeline_v3.py --tag v10 --skip-gen --skip-train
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
LOG = os.path.join(ROOT, 'data', 'pipeline_v3.log')


def log(msg):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(cmd, tail=8, env=None):
    log('$ ' + ' '.join(cmd))
    t = time.perf_counter()
    e = dict(os.environ)
    e['PYTHONIOENCODING'] = 'utf-8'
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', env=e)
    dt = time.perf_counter() - t
    for ln in (p.stdout or '').strip().splitlines()[-tail:]:
        log('  | ' + ln)
    if p.returncode != 0:
        log('  ! 退出码 %d' % p.returncode)
        for ln in (p.stderr or '').strip().splitlines()[-10:]:
            log('  ! ' + ln)
    log('  (%.0fs)' % dt)
    return p


def count(prefix):
    d = os.path.dirname(prefix) or '.'
    base = os.path.basename(prefix) + '_s'
    return len(glob.glob(os.path.join(ROOT, d, base + '*.npz')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', default='data/nn7_b10c128.pt',
                    help='基线网络：既用来生成数据，也用来对打')
    ap.add_argument('--tag', default='v10', help='这一代的名字，产物前缀 data/<tag>')
    ap.add_argument('--games', type=int, default=240)
    ap.add_argument('--seed0', type=int, default=90000)
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--playouts', type=int, default=400)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--channels', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=8e-4)
    ap.add_argument('--duel-games', type=int, default=140)
    ap.add_argument('--duel-playouts', type=int, default=400)
    ap.add_argument('--duel-procs', type=int, default=4)
    ap.add_argument('--alpha', type=float, default=0.05,
                    help='接受新网络的显著性阈值（双侧二项检验）')
    ap.add_argument('--skip-gen', action='store_true')
    ap.add_argument('--skip-train', action='store_true')
    a = ap.parse_args()

    os.chdir(ROOT)
    data_prefix = os.path.join('data', a.tag)
    merged = os.path.join('data', '%s_train.npz' % a.tag)
    net_new = os.path.join('data', '%s_b%dc%d.pt'
                           % (a.tag, a.blocks, a.channels))
    duel_tag = '%sv%s' % (a.tag, os.path.basename(a.net).split('_')[0])
    duel_json = os.path.join('data', 'duel_%s.json' % duel_tag)
    verdict = os.path.join('data', 'pipeline_v3_verdict.json')

    log('=== pipeline_v3 启动 tag=%s 基线=%s ===' % (a.tag, a.net))

    # ---- A. 数据 ----
    if not a.skip_gen:
        have = count(data_prefix)
        if have >= a.games:
            log('A 数据已有 %d/%d 局，跳过生成' % (have, a.games))
        else:
            log('A 生成数据 %d 局（已有 %d）' % (a.games, have))
            p = run([PY, 'tools/gen_data.py', '--net', a.net,
                     '--out', data_prefix, '--games', str(a.games),
                     '--seed0', str(a.seed0), '--procs', str(a.procs),
                     '--playouts', str(a.playouts)], tail=4)
            if p.returncode != 0:
                log('! 数据不足，继续用现有的（断点续跑后重跑本脚本即可）')
    else:
        log('A 跳过数据生成')

    # ---- B. 合并 ----
    n = count(data_prefix)
    if n == 0:
        log('! 没有任何数据，退出')
        return 1
    log('B 合并 %d 局 -> %s（--clamp 30）' % (n, merged))
    p = run([PY, 'tools/build_dataset.py', '--out', merged,
             '--in', '%s_s*.npz' % data_prefix, '--clamp', '30'], tail=5)
    if p.returncode != 0 or not os.path.exists(os.path.join(ROOT, merged)):
        log('! 合并失败，退出')
        return 1

    # ---- C. 训练 ----
    if a.skip_train:
        log('C 跳过训练')
    else:
        log('C 训练 %s（b%dc%d, %d epoch）'
            % (net_new, a.blocks, a.channels, a.epochs))
        p = run([PY, '-m', 'flyknife.nntrain', '--data', merged,
                 '--out', net_new, '--epochs', str(a.epochs),
                 '--batch', '256', '--lr', str(a.lr),
                 '--blocks', str(a.blocks), '--channels', str(a.channels)],
                tail=8)
        if p.returncode != 0 or not os.path.exists(os.path.join(ROOT, net_new)):
            log('! 训练失败，退出')
            return 1

    if not os.path.exists(os.path.join(ROOT, net_new)):
        log('! 缺少 %s，退出' % net_new)
        return 1

    # ---- D. 同源对打 ----
    log('D 对打 %s vs %s（%d 局，%dp）'
        % (net_new, a.net, a.duel_games, a.duel_playouts))
    run([PY, 'tools/duel_nn_mp.py', '--a', net_new, '--b', a.net,
         '--games', str(a.duel_games), '--playouts', str(a.duel_playouts),
         '--resign', '30', '--procs', str(a.duel_procs),
         '--tag', duel_tag], tail=6)

    # ---- E. 判定 ----
    jp = os.path.join(ROOT, duel_json)
    if not os.path.exists(jp):
        log('! 没有对打结果 %s，无法判定' % duel_json)
        return 1
    d = json.load(open(jp, encoding='utf-8'))
    n_dec = d['win_a'] + d['win_b']
    wr = d['win_a'] / n_dec if n_dec else 0.0
    p = d.get('p', 1.0)
    accept = (wr > 0.5 and p < a.alpha)
    log('=== 判定：%s %d : %d %s（和 %d），胜率 %.1f%%，p=%.4f -> %s ==='
        % (a.tag, d['win_a'], d['win_b'], a.net, d.get('draw', 0),
           100 * wr, p, 'ACCEPT' if accept else 'REJECT'))
    rec = dict(tag=a.tag, base=a.net, new=net_new, win_a=d['win_a'],
               win_b=d['win_b'], draw=d.get('draw', 0), winrate=round(wr, 4),
               p=p, alpha=a.alpha, verdict='ACCEPT' if accept else 'REJECT',
               games=a.duel_games, playouts=a.duel_playouts,
               data_games=n, ts=time.strftime('%Y-%m-%d %H:%M:%S'))
    hist = []
    if os.path.exists(verdict):
        try:
            hist = json.load(open(verdict, encoding='utf-8'))
            if isinstance(hist, dict):
                hist = [hist]
        except Exception:
            hist = []
    hist.append(rec)
    with open(verdict, 'w', encoding='utf-8') as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    log('判定记录写入 %s' % verdict)
    return 0


if __name__ == '__main__':
    sys.exit(main())
