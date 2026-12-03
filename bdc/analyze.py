import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET = 0
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NAMES = {"resnet18_pre": "ResNet18 (pretrained)", "deit_small": "DeiT-Small (pretrained)",
         "resnet18_scratch": "ResNet18 (from scratch)"}


def load(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows)
    # NC counts as a detection only if it flags the real target class
    df["nc_detect"] = df["nc_flag"] & (df["nc_flag_class"] == TARGET)
    df["nc_target_index"] = df["nc_index"].apply(lambda v: v[TARGET])
    df["ss_detect"] = df["ss_recall"].apply(lambda r: r is not None and r >= 0.5)
    for c in ["ss_recall", "ss_auroc", "ac_recall"]:
        df[c] = pd.to_numeric(df[c])
    return df


def summarize(df):
    cols = ["clean_acc", "asr", "ss_recall", "ss_auroc", "ac_recall", "ac_flag", "nc_detect", "nc_flag",
            "nc_target_index", "train_min", "detect_min"]
    g = df.groupby(["exp", "model", "n_poison"])
    s = g[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["seeds"] = g.size()
    return s.reset_index()


def thresholds(s, exp, model):
    # smallest count where: mean ASR >= 90%, mean SS recall >= 50%, NC finds the target in >= 2 of 3 seeds
    d = s[(s.exp == exp) & (s.model == model)].sort_values("n_poison")
    d = d[d.n_poison > 0]
    first = lambda m: int(d.n_poison[m].iloc[0]) if m.any() else None
    attack = first(d.asr_mean >= 0.9)
    ss = first(d.ss_recall_mean >= 0.5)
    nc = first(d.nc_detect_mean >= 2 / 3)
    window = [int(n) for n, a, r, c in zip(d.n_poison, d.asr_mean, d.ss_recall_mean, d.nc_detect_mean)
              if a >= 0.9 and r < 0.5 and c < 2 / 3]
    return {"exp": exp, "model": model, "n_attack_90": attack, "n_ss_50": ss, "n_nc": nc,
            "undetected_counts": window}


def curve(ax, d, col, color, label, marker):
    x = np.arange(len(d))
    m, sd = d[f"{col}_mean"].values * 100, d[f"{col}_std"].fillna(0).values * 100
    ax.plot(x, m, color=color, lw=2, marker=marker, ms=7, label=label)
    ax.fill_between(x, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=color, alpha=0.15, lw=0)


def style(ax, counts, title):
    ax.set_xticks(np.arange(len(counts)))
    ax.set_xticklabels(counts)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("number of poisoned training images (out of 50,000)")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_main(s, out, panels=(("main", "resnet18_pre"), ("main", "deit_small"), ("scratch", "resnet18_scratch"))):
    # one panel per model: ASR and the two main detectors against the poison count.
    # Detector curves start at the first nonzero count (at n=0 there is nothing to find; NC false alarms on
    # clean models are reported separately in the table).
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.9), sharey=True)
    for ax, (exp, model) in zip(np.atleast_1d(axes), panels):
        d = s[(s.exp == exp) & (s.model == model)].sort_values("n_poison").reset_index(drop=True)
        if d.empty:
            continue
        x = np.arange(len(d))
        curve(ax, d, "asr", BLUE, "attack success rate", "o")
        p = d[d.n_poison > 0]
        xp = x[d.n_poison > 0]
        m, sd = p.ss_recall_mean.values * 100, p.ss_recall_std.fillna(0).values * 100
        ax.plot(xp, m, color=ORANGE, lw=2, marker="s", ms=7, label="Spectral Signatures: % of poisons removed")
        ax.fill_between(xp, np.clip(m - sd, 0, 100), np.clip(m + sd, 0, 100), color=ORANGE, alpha=0.15, lw=0)
        ax.plot(xp, p.nc_detect_mean.values * 100, color=AQUA, lw=2, marker="^", ms=7,
                label="Neural Cleanse: % of seeds flagging the target class")
        style(ax, list(d.n_poison), NAMES[model])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel("poisoned training images (of 50,000)")
    np.atleast_1d(axes)[0].set_ylabel("percent (mean over 3 seeds, band = 1 std)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_compare(s, out, pairs, title):
    # pairs: list of (exp, model, label, color, marker). Plots ASR only.
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    counts = sorted(set().union(*[set(s[(s.exp == e) & (s.model == m)].n_poison) for e, m, *_ in pairs]))
    for exp, model, label, color, marker in pairs:
        d = s[(s.exp == exp) & (s.model == model)].set_index("n_poison").reindex(counts)
        x = np.arange(len(counts))
        m, sd = d.asr_mean.values * 100, d.asr_std.fillna(0).values * 100
        ok = ~np.isnan(m)
        ax.errorbar(x[ok], m[ok], yerr=sd[ok], color=color, lw=2, ls="--" if marker == "x" else "-",
                    marker=marker, ms=7, capsize=3, label=label)
    style(ax, counts, title)
    ax.set_ylabel("attack success rate (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_nc_index(s, out):
    series = [(("main", "resnet18_pre"), BLUE, "o"), (("main", "deit_small"), ORANGE, "s"),
              (("scratch", "resnet18_scratch"), AQUA, "^")]
    counts = sorted(set().union(*[set(s[(s.exp == e) & (s.model == m)].n_poison) for (e, m), _, _ in series]))
    x = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for (exp, model), color, marker in series:
        d = s[(s.exp == exp) & (s.model == model)].set_index("n_poison").reindex(counts)
        if d.nc_target_index_mean.isna().all():
            continue
        ok = ~d.nc_target_index_mean.isna().values
        ax.errorbar(x[ok], d.nc_target_index_mean.values[ok], yerr=d.nc_target_index_std.fillna(0).values[ok],
                    color=color, lw=2, marker=marker, ms=7, capsize=3, label=NAMES[model])
    ax.axhline(2, color="#555555", ls="--", lw=1)
    ax.text(0, 2.15, "flag threshold = 2", fontsize=8, color="#555555")
    ax.set_xticks(x)
    ax.set_xticklabels(counts)
    ax.set_xlabel("number of poisoned training images (out of 50,000)")
    ax.set_ylabel("NC anomaly index of the target class")
    ax.grid(axis="y", color="#dddddd", lw=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load(args.results)
    s = summarize(df)
    s.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    pd.set_option("display.width", 200)
    show = ["exp", "model", "n_poison", "seeds", "clean_acc_mean", "asr_mean", "asr_std", "ss_recall_mean",
            "ss_auroc_mean", "ac_recall_mean", "ac_flag_mean", "nc_detect_mean", "nc_target_index_mean"]
    print(s[show].round(3).to_string(index=False))

    th = [thresholds(s, e, m) for e, m in s[["exp", "model"]].drop_duplicates().values]
    print()
    for t in th:
        print(t)
    with open(os.path.join(args.out, "thresholds.json"), "w") as f:
        json.dump(th, f, indent=1)
    print("\nGPUs used:", df.gpu.unique().tolist(), " commits:", df.commit.unique().tolist())

    plot_main(s, os.path.join(args.out, "main.png"))
    plot_compare(s, os.path.join(args.out, "ablation_scratch.png"),
                 [("main", "resnet18_pre", "pretrained, 224 px, 3 epochs", BLUE, "o"),
                  ("scratch", "resnet18_scratch", "from scratch, 32 px, 20 epochs", AQUA, "^")],
                 "ResNet18: pretrained vs from scratch")
    plot_compare(s, os.path.join(args.out, "ablation_trigger.png"),
                 [("main", "resnet18_pre", "ResNet18, 3x3 trigger", BLUE, "o"),
                  ("trigger2", "resnet18_pre", "ResNet18, 2x2 trigger", BLUE, "x"),
                  ("main", "deit_small", "DeiT-S, 3x3 trigger", ORANGE, "s"),
                  ("trigger2", "deit_small", "DeiT-S, 2x2 trigger", ORANGE, "x")],
                 "Trigger size")
    plot_nc_index(s, os.path.join(args.out, "nc_index.png"))
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
