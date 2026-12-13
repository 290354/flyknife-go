"""构建训练集：合并多个 npz，并对 score 标签做口径处理。

口径演进（这段是本项目最重要的一条教训）：

  早期版本（本文件的初版）用 `|score| <= --max-score` **丢弃**大目差样本，
  理由是“满盘/填盘病理局的截断标签”。这个判断**是错的**。引擎在
  `flyknife/nndata.py` 里有认输截断：`move_number >= 45` 且双方飞刀用完、
  落后 >= resign_thr 连续两次就直接写 `resign: True`，终局 score 是
  ±60 的**删失值**。v6/v8/v9 的终局 |score| 中位数分别是 42/60/50.5，
  40% 的局落在 60 上——这不是脏数据，而是**正常的一边倒对局**。
  按 |score| <= 45 丢样本会把 90% 以上的数据丢掉，网络反而学不会大差局面。

现在的口径：
  * `--clamp N`（**推荐**）：不丢样本，只把 |score| 裁到 N。边界 bin 吸收溢出，
    与 `flyknife/nn.py` 的 `score_target` 一致。9 路盘推荐 30。
  * `--max-score N`：旧的丢样本行为，仅为复现旧结果保留，不建议再用。
  * `--drop-draw`：丢掉和局。

用法：
    python tools/build_dataset.py --out data/v9_train.npz \
        --in 'data/v9_s*.npz' --clamp 30
    python tools/build_dataset.py --out data/v9_train.npz \
        --in 'data/v9_s*.npz' --in data/v8_s*.npz --clamp 30 --report
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def expand(pats):
    out = []
    for p in pats:
        g = sorted(glob.glob(p))
        if g:
            out.extend(g)
        elif os.path.exists(p):
            out.append(p)
        else:
            print('  [跳过] 找不到 %s' % p)
    # 去重保序
    seen = set()
    uniq = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def build(paths, max_score=None, drop_draw=False, clamp=0.0, verbose=True):
    feats, pis, zs, scs = [], [], [], []
    kept = dropped = 0
    for p in paths:
        d = np.load(p)
        if 'score' not in d:
            if verbose:
                print('  [跳过] %s 没有 score 字段（旧格式）' % p)
            continue
        f, pi, z, sc = d['feats'], d['pi'], d['z'], d['score']
        ok = np.ones(len(f), dtype=bool)
        if max_score is not None:
            ok &= np.abs(sc) <= max_score
        if drop_draw:
            ok &= np.abs(z) > 0.999
        sc = sc[ok]
        if clamp > 0:
            sc = np.clip(sc, -clamp, clamp)
        n_ok = int(ok.sum())
        kept += n_ok
        dropped += len(f) - n_ok
        if n_ok:
            feats.append(f[ok])
            pis.append(pi[ok])
            zs.append(z[ok])
            scs.append(sc[ok])
        if verbose:
            print('  %-40s %6d -> %6d  (丢 %d)'
                  % (os.path.basename(p), len(f), n_ok, len(f) - n_ok))
    if not feats:
        raise SystemExit('没有可用样本')
    out = {'feats': np.concatenate(feats), 'pi': np.concatenate(pis),
           'z': np.concatenate(zs), 'score': np.concatenate(scs)}
    if verbose:
        print('合计 %d 样本（丢弃 %d，占 %.1f%%）'
              % (kept, dropped, 100.0 * dropped / max(1, kept + dropped)))
        print('  |score| 均值 %.2f  p95 %.2f  最大 %.1f'
              % (float(np.abs(out['score']).mean()),
                 float(np.percentile(np.abs(out['score']), 95)),
                 float(np.abs(out['score']).max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inputs', nargs='+', action='append',
                    required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-score', type=float, default=None,
                    help='旧行为：丢弃 |score| > N 的样本。已不推荐，'
                         '会丢掉认输截断局；请改用 --clamp')
    ap.add_argument('--clamp', type=float, default=0.0,
                    help='把 |score| 裁剪到 N（不丢样本）。9 路盘推荐 30')
    ap.add_argument('--drop-draw', action='store_true')
    ap.add_argument('--shuffle', type=int, default=0, metavar='SEED')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    pats = [p for grp in a.inputs for p in grp]
    paths = expand(pats)
    print('输入 %d 个文件' % len(paths))
    d = build(paths, a.max_score, a.drop_draw, a.clamp)
    if a.shuffle:
        rng = np.random.default_rng(a.shuffle)
        idx = rng.permutation(len(d['feats']))
        d = {k: v[idx] for k, v in d.items()}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.savez_compressed(a.out, **d)
    print('已写 %s  %.1f MB  %d 样本'
          % (a.out, os.path.getsize(a.out) / 1e6, len(d['feats'])))


if __name__ == '__main__':
    main()
