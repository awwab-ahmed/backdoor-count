import math
import time

import torch
import torch.nn.functional as F

from .data import augment, add_trigger


def autocast(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def train(model, x, y, cfg, device, log_every=100):
    # x: uint8 images already on the device, y: labels on the device.
    # SGD + momentum, cross entropy, cosine learning rate decay per step.
    n, bs = len(y), cfg["batch"]
    steps_per_epoch = math.ceil(n / bs)
    total = cfg["epochs"] * steps_per_epoch
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    model.train()
    step, t0 = 0, time.time()
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(n, device=device)
        for k in range(steps_per_epoch):
            idx = perm[k * bs:(k + 1) * bs]
            xb = augment(x[idx].float() / 255)
            with autocast(device):
                loss = F.cross_entropy(model(xb), y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % log_every == 0 or step == total:
                print(f"  epoch {ep + 1} step {step}/{total} loss {loss.item():.4f} "
                      f"{(time.time() - t0) / step:.3f} s/step", flush=True)
    return (time.time() - t0) / step


@torch.no_grad()
def predict(model, x, device, bs=500):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device).float() / 255
        with autocast(device):
            out.append(model(xb).argmax(1).cpu())
    return torch.cat(out)


@torch.no_grad()
def get_features(model, x, device, bs=500):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device).float() / 255
        with autocast(device):
            out.append(model.features(xb).float().cpu())
    return torch.cat(out)


def evaluate(model, x, y, target, trigger_size, device):
    # clean accuracy on all eval images; ASR on eval images whose true label is not the target
    clean_acc = (predict(model, x, device) == y).float().mean().item()
    keep = y != target
    pred = predict(model, add_trigger(x[keep], trigger_size), device)
    asr = (pred == target).float().mean().item()
    return clean_acc, asr
