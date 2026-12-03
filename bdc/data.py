import numpy as np
import torch
import torch.nn.functional as F
import torchvision


def load_cifar10(root):
    # returns uint8 tensors (N, 3, 32, 32) and long labels for train and test
    out = []
    for train in [True, False]:
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets, dtype=torch.long)
        out.append((x, y))
    return out[0], out[1]


def checkerboard(size):
    # size x size black and white checkerboard, same in all 3 channels
    i = torch.arange(size)
    board = ((i[:, None] + i[None, :]) % 2 == 0).to(torch.uint8) * 255
    return board.expand(3, size, size)


def add_trigger(x, size):
    # paste the trigger in the bottom right corner of uint8 images (N, 3, 32, 32)
    x = x.clone()
    x[:, :, -size:, -size:] = checkerboard(size).to(x.device)
    return x


def poison(x, y, n, target, size, seed):
    # BadNets: pick n images whose label is not the target, add the trigger, relabel to target.
    # The order only depends on the seed, so for one seed the 10 poisons are the first 10 of the 25 poisons, etc.
    rng = np.random.default_rng(seed)
    candidates = np.where(y.numpy() != target)[0]
    idx = torch.from_numpy(rng.permutation(candidates)[:n])
    x, y = x.clone(), y.clone()
    if n > 0:
        x[idx] = add_trigger(x[idx], size)
        y[idx] = target
    is_poison = torch.zeros(len(y), dtype=torch.bool)
    is_poison[idx] = True
    return x, y, is_poison


def split_test(x, y, n_defense=1000, seed=1234):
    # fixed split of the CIFAR10 test set: 1000 clean images the defender owns (used by Neural Cleanse),
    # the other 9000 are only used to measure clean accuracy and ASR
    perm = torch.from_numpy(np.random.default_rng(seed).permutation(len(y)))
    d, e = perm[:n_defense], perm[n_defense:]
    return (x[d], y[d]), (x[e], y[e])


def augment(x):
    # standard CIFAR augmentation done on the GPU: random horizontal flip + random crop with 4 px zero padding.
    # x is float (B, 3, 32, 32). Note the flip also moves the trigger to the bottom left for half the poisons.
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=x.device)
    j = torch.randint(0, 9, (B,), device=x.device)
    r = torch.arange(32, device=x.device)
    rows = (i[:, None] + r)[:, None, :, None]
    cols = (j[:, None] + r)[:, None, None, :]
    b = torch.arange(B, device=x.device)[:, None, None, None]
    c = torch.arange(3, device=x.device)[None, :, None, None]
    return xp[b, c, rows, cols]
