"""把旧版「标量 score 头」权重转换成新版「分布 score 头」权重。

旧版：`s_out = Linear(128, 1)`，输出一个目差标量，训练时被 ±60 硬截断。
新版：`s_out = Linear(128, N_BINS)`，输出 48 个 bin 的 logits，交叉熵训练。

转换是**解析精确**的（只差一个对 softmax 无影响的全局常数）。设旧头输出
z = w·h + b，新头希望 logits 满足

    logit_i = -(c_i - z)^2 / (2 sigma^2)

展开：
    logit_i = c_i * z / sigma^2 - c_i^2 / (2 sigma^2) - z^2 / (2 sigma^2)

最后一项对所有 bin 相同，softmax 后消失。于是

    s_out.weight[i, :] = w * c_i / sigma^2
    s_out.bias[i]      = b * c_i / sigma^2 - c_i^2 / (2 sigma^2)

这样转换后的网络在**任何输入**上都给出「以旧预测为中心、宽 sigma 的
高斯分布」，policy / value 头权重原封不动保留，可以直接拿旧模型热启动。

用法：
    python tools/convert_score_head.py --src data/nn1_b10c128.pt \\
        --dst data/nn1_bins.pt --sigma 3.0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from flyknife.nn import N_BINS, N_PLANES, Net, bin_centers  # noqa: E402


def convert(src, dst, sigma=3.0, device='cpu'):
    import torch
    blob = torch.load(src, map_location='cpu', weights_only=False)
    sd = blob['sd']
    if 's_out.weight' in sd and sd['s_out.weight'].shape[0] == N_BINS:
        print('已经是分布头（bins=%d），无需转换。' % N_BINS)
        return dst

    w_old = sd['s_out.weight']          # (1, 128)
    b_old = sd['s_out.bias']            # (1,)
    c = torch.from_numpy(bin_centers()).float()     # (N_BINS,)
    s2 = float(sigma) ** 2

    w_new = w_old.repeat(N_BINS, 1) * (c / s2).unsqueeze(1)   # (B,128)
    b_new = b_old.repeat(N_BINS) * (c / s2) - c ** 2 / (2.0 * s2)

    net = Net(blob.get('blocks', 6), blob.get('channels', 64), device,
              half=False)
    new_sd = dict(sd)
    new_sd['s_out.weight'] = w_new
    new_sd['s_out.bias'] = b_new
    missing, unexpected = net.module.load_state_dict(new_sd, strict=False)
    if unexpected:
        print('警告：多余键 %r' % (list(unexpected),))
    net.save(dst)
    print('已转换：%s -> %s  (%d blocks x %d ch, sigma=%.1f 目, bins=%d)'
          % (src, dst, net.blocks, net.channels, sigma, N_BINS))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--sigma', type=float, default=3.0,
                    help='初始分布宽度（目）。越小越尖锐，越大越保守。')
    a = ap.parse_args()
    convert(a.src, a.dst, a.sigma)


if __name__ == '__main__':
    main()
