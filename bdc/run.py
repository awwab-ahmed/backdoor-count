import argparse
import glob
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
import yaml

from .data import load_cifar10, poison, split_test
from .detect import activation_clustering, neural_cleanse, spectral_signatures
from .models import build_model
from .train import evaluate, get_features, train

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def job_key(row):
    return f"{row['exp']}|{row['model']}|{row['n_poison']}|{row['seed']}"


def finished_jobs(out_dir):
    # every result file in the folder counts, so a run can be resumed or split over several workers
    done = set()
    for path in glob.glob(os.path.join(out_dir, "*.jsonl")):
        with open(path) as f:
            for line in f:
                if line.strip():
                    done.add(job_key(json.loads(line)))
    return done


def make_jobs(configs):
    # seed-major order: seed 0 of every experiment runs first, so a partial run still has every curve
    jobs = []
    for order, cfg in enumerate(configs):
        for seed in cfg["seeds"]:
            for model in cfg["models"]:
                for n in cfg["counts"]:
                    jobs.append((seed, order, model, n, cfg))
    jobs.sort(key=lambda j: (j[0], j[1]))
    return jobs


def run_one(cfg, mcfg, model_name, n, seed, data, device):
    (xtr, ytr), (xd, yd), (xe, ye) = data
    target, tsize = cfg["target"], cfg["trigger_size"]
    set_seed(seed)

    xp, yp, is_p = poison(xtr, ytr, n, target, tsize, seed)
    model = build_model(model_name, mcfg["img_size"]).to(device).to(memory_format=torch.channels_last)

    t0 = time.time()
    sec_per_step = train(model, xp.to(device), yp.to(device), mcfg, device)
    train_min = (time.time() - t0) / 60
    clean_acc, asr = evaluate(model, xe, ye, target, tsize, device)
    print(f"  clean acc {clean_acc:.4f}  ASR {asr:.4f}", flush=True)

    # Spectral Signatures and Activation Clustering look at the images labeled as the target class.
    # All poisons carry that label, so the other classes can only add false positives, not find poisons.
    cls = yp == target
    feats = get_features(model, xp[cls], device)
    row = {}
    row.update(spectral_signatures(feats, is_p[cls]))
    row.update(activation_clustering(feats, is_p[cls], seed))

    t1 = time.time()
    nc = cfg["nc"]
    row.update(neural_cleanse(model, xd, yd, device, nc["steps"], nc["batch"], nc["lr"],
                              nc["init_lambda"], seed))
    detect_min = (time.time() - t1) / 60
    print(f"  SS recall {row['ss_recall']}  AC flag {row['ac_flag']}  NC flag {row['nc_flag']} "
          f"(class {row['nc_flag_class']}, target index {row['nc_index'][target]:.2f})", flush=True)

    row.update({"clean_acc": clean_acc, "asr": asr, "sec_per_step": sec_per_step,
                "train_min": train_min, "detect_min": detect_min})
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--data", default="./data")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--max_hours", type=float, default=None, help="do not start new runs after this many hours")
    args = p.parse_args()
    start = time.time()

    configs = [yaml.safe_load(open(c)) for c in args.config]
    model_cfgs = yaml.safe_load(open(os.path.join(REPO, "configs", "models.yaml")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"device {device} ({gpu}), torch {torch.__version__}, commit {git_commit()}", flush=True)

    (xtr, ytr), (xte, yte) = load_cifar10(args.data)
    defense, evalset = split_test(xte, yte)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"results_w{args.worker}.jsonl")
    jobs = make_jobs(configs)[args.worker::args.num_workers]
    print(f"{len(jobs)} jobs for worker {args.worker}/{args.num_workers}", flush=True)

    for seed, _, model_name, n, cfg in jobs:
        if args.max_hours and (time.time() - start) / 3600 > args.max_hours:
            print("time budget used up, stopping")
            break
        key = f"{cfg['name']}|{model_name}|{n}|{seed}"
        if key in finished_jobs(args.out_dir):
            print(f"skip {key} (already done)")
            continue
        mcfg = dict(model_cfgs[model_name])
        mcfg.update(cfg.get("model_overrides", {}))

        # optional subsets, only used by the smoke test
        tr = (xtr[:cfg["train_subset"]], ytr[:cfg["train_subset"]]) if cfg.get("train_subset") else (xtr, ytr)
        ev = (evalset[0][:cfg["eval_subset"]], evalset[1][:cfg["eval_subset"]]) if cfg.get("eval_subset") else evalset

        print(f"=== {key}  trigger {cfg['trigger_size']}x{cfg['trigger_size']}", flush=True)
        row = run_one(cfg, mcfg, model_name, n, seed, (tr, defense, ev), device)
        row.update({"exp": cfg["name"], "model": model_name, "n_poison": n, "seed": seed,
                    "trigger_size": cfg["trigger_size"], "train_size": len(tr[1]),
                    "model_cfg": mcfg, "nc_cfg": cfg["nc"], "gpu": gpu,
                    "torch": torch.__version__, "commit": git_commit(),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
