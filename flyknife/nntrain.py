"""GPU 训练：AlphaZero 式三头损失（policy CE + value MSE + score CE）。

对照 KataGo 的训练配方做了以下取舍（9 路小盘 + 单卡 3050）：

  * **损失权重** 1.0 / 1.5 / 0.25：value 权重高于 policy。小盘上价值
    信号更稠密（每局上百个局面），policy 目标只有 82 维且 top-1 往往
    被 RAVE 拉平，所以价值更值得投容量。
  * **score 分布头**：目标不是标量而是 48 个 bin（1.5 目一格，±36 目）
    上的概率分布，损失是交叉熵。KataGo 证明它对 value 学习有明显加速
    作用；用分布而不是点回归，是为了不让真实存在的“整盘被吃”局把
    全部标签压在 ±60 边界上。
  * **对称增广**：8 重二面体变换在线做（只对 9×9 平面做，全局特征
    不变）。9 路盘上这是 8 倍数据，成本几乎为零。
  * **AdamW + cosine**，warmup 200 步。BatchNorm 下 lr 1e-3 稳定。
  * **bf16 autocast**（3050 是 Ampere，支持 bf16；比 fp16 不需要 GradScaler）。

用法：
    python -m flyknife.nntrain --data data/nn1.npz --out data/nn1.pt \
        --epochs 20 --batch 256
"""
import argparse
import os
import time

import numpy as np

from .nn import N_BINS, N_PLANES, Net, bin_centers, score_targets


def _augment(x, pi, rng):
    """8 重二面体对称增广（就地变换 9×9 平面）。"""
    k = rng.integers(0, 8)
    rot = k % 4
    flip = k >= 4
    if rot:
        x = np.rot90(x, rot, axes=(2, 3))
        grid = pi[:, :81].reshape(-1, 9, 9)
        grid = np.rot90(grid, rot, axes=(1, 2))
        pi = np.concatenate([grid.reshape(-1, 81), pi[:, 81:82]], axis=1)
    if flip:
        x = np.flip(x, axis=3)
        grid = pi[:, :81].reshape(-1, 9, 9)
        grid = np.flip(grid, axis=2)
        pi = np.concatenate([grid.reshape(-1, 81), pi[:, 81:82]], axis=1)
    return np.ascontiguousarray(x), np.ascontiguousarray(pi)


def evaluate_split(net, data, batch=512):
    """返回 (policy_top1_acc, policy_ce, value_mse, score_mae)。"""
    import torch
    x = data['feats']
    pi = data['pi']
    z = data['z']
    sc = data['score']
    n = len(x)
    acc = ce = vmse = smae = 0.0
    net.module.eval()
    with torch.no_grad():
        for i in range(0, n, batch):
            xb = torch.from_numpy(x[i:i + batch]).to(net.device)
            pib = torch.from_numpy(pi[i:i + batch]).to(net.device)
            zb = torch.from_numpy(z[i:i + batch]).to(net.device)
            scb = torch.from_numpy(sc[i:i + batch]).to(net.device)
            logits, val, scv = net.module(xb)
            logp = torch.log_softmax(logits, dim=1)
            b = xb.shape[0]
            ce += float(-(pib * logp).sum(dim=1).mean()) * b
            pred = logits.argmax(dim=1)
            tgt = pib.argmax(dim=1)
            acc += float((pred == tgt).float().mean()) * b
            vmse += float(((val - zb) ** 2).mean()) * b
            centers = torch.from_numpy(bin_centers()).to(net.device)
            exp_sc = (torch.softmax(scv.float(), dim=1)
                      * centers.float()).sum(dim=1)
            smae += float((exp_sc - scb).abs().mean()) * b
    net.module.train()
    return acc / n, ce / n, vmse / n, smae / n


def train(data_path, out_path, epochs=20, batch=256, lr=1e-3, blocks=6,
          channels=64, val_frac=0.05, w_policy=1.0, w_value=1.5,
          w_score=0.25, augment=True, seed=0, device=None, log_every=50,
          patience=None, verbose=True):
    import torch
    from .nndata import load as load_npz
    d = load_npz(data_path)
    n = len(d['feats'])
    if n == 0:
        raise SystemExit('数据集为空')
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    nval = max(1, int(n * val_frac))
    vi, ti = idx[:nval], idx[nval:]
    train_d = {k: v[ti] for k, v in d.items()}
    val_d = {k: v[vi] for k, v in d.items()}
    if verbose:
        print('数据 %d 样本 -> 训练 %d / 验证 %d' %
              (n, len(ti), len(vi)), flush=True)

    net = Net(blocks, channels, device)
    if verbose:
        print('设备 %s | 参数量 %.2fM' %
              (net.device, sum(p.numel() for p in net.module.parameters()) / 1e6),
              flush=True)
    opt = torch.optim.AdamW(net.module.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(ti) // batch)
    total = epochs * steps_per_epoch
    warm = min(200, max(1, total // 20))

    def lr_at(step):
        if step < warm:
            return lr * (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return lr * 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))

    use_amp = net.device.type == 'cuda'
    scaler = None      # bf16 不需要 GradScaler
    hist = []
    best = 1e9
    bad = 0
    step = 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        perm = rng.permutation(len(ti))
        run = {'loss': 0.0, 'p': 0.0, 'v': 0.0, 's': 0.0, 'n': 0}
        for si in range(steps_per_epoch):
            sel = perm[si * batch:(si + 1) * batch]
            if len(sel) < 4:
                continue
            x = train_d['feats'][sel]
            pi = train_d['pi'][sel]
            z = train_d['z'][sel]
            sc = train_d['score'][sel]
            if augment:
                x, pi = _augment(x, pi, rng)
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            xb = torch.from_numpy(x).to(net.device)
            pib = torch.from_numpy(pi).to(net.device)
            zb = torch.from_numpy(z).to(net.device)
            scb = torch.from_numpy(score_targets(sc)).to(net.device)
            with torch.autocast(device_type=net.device.type,
                                dtype=torch.bfloat16, enabled=use_amp):
                logits, val, scv = net.module(xb)
                logp = torch.log_softmax(logits.float(), dim=1)
                lp = -(pib * logp).sum(dim=1).mean()
                lv = ((val.float() - zb) ** 2).mean()
                # score 分布头的交叉熵（软标签，相邻 bin 线性插值）
                ls = -(scb * torch.log_softmax(scv.float(), dim=1)).sum(dim=1).mean()
                loss = w_policy * lp + w_value * lv + w_score * ls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.module.parameters(), 5.0)
            opt.step()
            step += 1
            run['loss'] += float(loss.detach())
            run['p'] += float(lp.detach())
            run['v'] += float(lv.detach())
            run['s'] += float(ls.detach())
            run['n'] += 1
            if verbose and step % log_every == 0:
                k = run['n']
                print('  step %d/%d | loss %.3f (p %.3f v %.3f s %.2f) | lr %.1e'
                      % (step, total, run['loss'] / k, run['p'] / k,
                         run['v'] / k, run['s'] / k, lr_at(step)), flush=True)
        acc, ce, vmse, smae = evaluate_split(net, val_d)
        el = time.perf_counter() - t0
        rec = {'epoch': ep + 1, 'loss': run['loss'] / max(1, run['n']),
               'val_acc': acc, 'val_ce': ce, 'val_mse': vmse,
               'val_score_mae': smae, 'sec': el}
        hist.append(rec)
        if verbose:
            print('epoch %d/%d | train loss %.3f | val top1 %.1f%% ce %.3f '
                  'mse %.4f scoreMAE %.2f | %.0fs'
                  % (ep + 1, epochs, rec['loss'], 100 * acc, ce, vmse, smae,
                     el), flush=True)
        score = vmse + ce
        if score < best - 1e-5:
            best = score
            bad = 0
            os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
            net.save(out_path)
        else:
            bad += 1
            if patience and bad >= patience:
                if verbose:
                    print('早停：%d 轮无提升' % bad, flush=True)
                break
    # 保证最终权重存在
    if not os.path.exists(out_path):
        net.save(out_path)
    return hist, net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--channels', type=int, default=64)
    ap.add_argument('--device', default=None)
    ap.add_argument('--patience', type=int, default=None)
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--val-frac', type=float, default=0.05)
    a = ap.parse_args()
    train(a.data, a.out, a.epochs, a.batch, a.lr, a.blocks, a.channels,
          device=a.device, patience=a.patience, log_every=a.log_every,
          val_frac=a.val_frac)


if __name__ == '__main__':
    main()
