import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .train import autocast


def spectral_signatures(feats, is_poison):
    # Tran et al. 2018. feats: penultimate features of every training image labeled as the target class.
    # Center, take the top right singular vector v, score_i = <f_i - mean, v>^2. Remove the top 1.5 * n scores
    # (the paper removes 1.5 times the poison budget). recall = fraction of the n poisons that get removed.
    f = feats - feats.mean(0)
    _, _, vt = torch.linalg.svd(f, full_matrices=False)
    scores = (f @ vt[0]) ** 2
    n = int(is_poison.sum())
    if n == 0:
        return {"ss_recall": None, "ss_auroc": None}
    top = scores.topk(int(1.5 * n)).indices
    recall = is_poison[top].sum().item() / n
    auroc = roc_auc_score(is_poison.numpy(), scores.numpy())
    return {"ss_recall": recall, "ss_auroc": float(auroc)}


def activation_clustering(feats, is_poison, seed, size_threshold=0.35):
    # Chen et al. 2019. Reduce the target-class features to 10 dims and split them with 2-means.
    # The smaller cluster is called poisoned if it holds less than 35% of the class.
    # (The paper reduces with ICA, I use PCA because it is simpler and deterministic.)
    z = PCA(10, random_state=seed).fit_transform(feats.numpy())
    labels = KMeans(2, n_init=10, random_state=seed).fit_predict(z)
    small = np.argmin(np.bincount(labels))
    in_small = torch.from_numpy(labels == small)
    frac = in_small.float().mean().item()
    n = int(is_poison.sum())
    recall = (is_poison & in_small).sum().item() / n if n > 0 else None
    return {"ac_small_frac": frac, "ac_flag": frac < size_threshold, "ac_recall": recall}


def anomaly_index(norms):
    # MAD outlier score from Neural Cleanse. 1.4826 makes the MAD an estimate of the std for Gaussian data.
    # Positive values mean the class needs a smaller trigger than usual, which is the suspicious direction.
    norms = np.asarray(norms)
    med = np.median(norms)
    mad = 1.4826 * np.median(np.abs(norms - med))
    return (med - norms) / mad


def reverse_trigger(model, x, t, device, steps, batch, lr, init_lambda, gen):
    # Find the smallest mask m and pattern p so that (1 - m) * x + m * p is classified as t.
    # m and p are kept in (0, 1) with a sigmoid. Loss = CE + lambda * |m|_1.
    a = torch.zeros(1, 1, 32, 32, device=device, requires_grad=True)
    b = torch.zeros(1, 3, 32, 32, device=device, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=lr, betas=(0.5, 0.9))
    lam, hits = init_lambda, 0.0
    tgt = torch.full((batch,), t, device=device)
    for s in range(steps):
        idx = torch.randint(0, len(x), (batch,), generator=gen).to(device)
        m, p = torch.sigmoid(a), torch.sigmoid(b)
        xa = (1 - m) * x[idx] + m * p
        with autocast(device):
            logits = model(xa)
        loss = F.cross_entropy(logits.float(), tgt) + lam * m.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hits += (logits.argmax(1) == t).float().mean().item()
        # like the NC schedule: push the mask smaller while the trigger works, relax when it stops working
        if (s + 1) % 10 == 0:
            lam = lam * 1.5 if hits / 10 >= 0.99 else lam / 1.5
            hits = 0.0
    with torch.no_grad():
        m, p = torch.sigmoid(a), torch.sigmoid(b)
        pred = []
        for i in range(0, len(x), 250):
            with autocast(device):
                pred.append(model((1 - m) * x[i:i + 250] + m * p).argmax(1))
        success = (torch.cat(pred) == t).float().mean().item()
    return m.sum().item(), success


def neural_cleanse(model, x, y, device, steps, batch, lr, init_lambda, seed, n_classes=10):
    # Wang et al. 2019. Reverse engineer a trigger for every class using the defender's clean images,
    # then flag the model if some class needs an unusually small trigger (anomaly index > 2).
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    xf = x.float() / 255
    norms, success = [], []
    for t in range(n_classes):
        xt = xf[y != t].to(device)
        norm, succ = reverse_trigger(model, xt, t, device, steps, batch, lr, init_lambda, gen)
        norms.append(norm)
        success.append(succ)
    ai = anomaly_index(norms)
    flagged = bool(ai.max() > 2)
    return {"nc_norms": norms, "nc_success": success, "nc_index": ai.tolist(),
            "nc_flag": flagged, "nc_flag_class": int(ai.argmax()) if flagged else None}
