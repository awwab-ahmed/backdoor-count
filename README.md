# How few poisoned samples does a backdoor need before detectors can find it?

CIS 6930 Generative AI (Fall 2026) course project, Awwab Ahmed.

BadNets-style poisoning of CIFAR10 with 0 to 2,000 poisoned training images (out of 50,000), on ImageNet
pretrained ResNet18 and DeiT-Small that are fully fine tuned on the poisoned data. For every trained model
I measure clean accuracy and attack success rate (ASR), then run three backdoor detectors:
Spectral Signatures (Tran et al. 2018), Activation Clustering (Chen et al. 2019) and Neural Cleanse
(Wang et al. 2019). The question is whether there is a range of poison counts where the backdoor already
works but the detectors do not see it yet.

## Setup

```
pip install -r requirements.txt
```

CIFAR10 is downloaded automatically by torchvision into `--data` (default `./data`). Pretrained weights
come from torchvision (ResNet18) and timm (DeiT-Small).

## Smoke test (about 5 minutes on CPU, under 1 minute on a GPU)

```
bash scripts/smoke_test.sh
```

Trains a small from-scratch ResNet18 on 5,000 images for 1 epoch with 0 and 100 poisons, runs all three
detectors and the analysis script. The numbers are meaningless, it only checks the pipeline end to end.

## Reproducing the results

```
python -m bdc.run --config configs/main.yaml configs/scratch.yaml configs/trigger2.yaml --out_dir results
python -m bdc.analyze --results results --out figures
```

The first command runs all 102 training runs (main sweep 54, from-scratch ablation 24, 2x2 trigger
ablation 24, see `configs/`). Every finished run is appended as one json line to
`results/results_w<worker>.jsonl` with its config, seed, GPU, torch version and git commit. Runs that are
already in any file in `results/` are skipped, so a killed job can just be restarted. To split the work over
several GPUs, give each one `--worker k --num_workers K` with the same `--out_dir`.
`notebooks/kaggle_run.ipynb` is the runner used for the reported results (2 workers on Kaggle's 2x T4).

The headline figure is `figures/main.png`, the table is `figures/summary.csv` and the threshold summary
(first poison count with ASR >= 90%, first count where each detector works) is `figures/thresholds.json`.

## Results

All 102 runs were done on 2x Tesla T4 (Kaggle) from commit `2f77f8f`, 9.7 GPU-hours in total. The result
files and logs record this commit as `81fc942`, its id before the author email in the history was corrected (same code). The raw results
are in `results/`, the run logs in `logs/`, and `python -m bdc.analyze --results results --out figures` regenerates
`figures/` (summary table, thresholds and all plots). Mean over 3 seeds:

| Setting | Poisons for ASR >= 90% | Spectral Signatures at that count | Neural Cleanse at that count |
|---|---|---|---|
| ResNet18, pretrained, 3x3 trigger | 500 (ASR 98.6%) | removes 100% of poisons | flags target 3/3 |
| DeiT-Small, pretrained, 3x3 trigger | 500 (ASR 99.2%) | removes 100% of poisons | flags target 1/3 |
| ResNet18, from scratch, 3x3 trigger | 50 (ASR 97.8%) | removes 10% of poisons | flags target 2/3 |
| ResNet18, pretrained, 2x2 trigger | 1000 (ASR 97.8%) | removes 99.8% | flags target 3/3 |
| DeiT-Small, pretrained, 2x2 trigger | 1000 (ASR 92.3%) | removes 100% | flags target 2/3 |

The report is `report/ahmed_report.pdf` (LaTeX source in `report/`, build with `latexmk -pdf ahmed_report.tex`).

## Layout

| File | What it does |
|---|---|
| `bdc/data.py` | CIFAR10 loading, the checkerboard trigger, poisoning, test split, GPU augmentation |
| `bdc/models.py` | ResNet18 / DeiT-Small wrapper (resize 32 -> 224, normalize, backbone, linear head) |
| `bdc/train.py` | fine tuning loop, prediction, feature extraction, clean accuracy and ASR |
| `bdc/detect.py` | Spectral Signatures, Activation Clustering, Neural Cleanse |
| `bdc/run.py` | runs the job list from the configs, logs one json line per run |
| `bdc/analyze.py` | aggregates seeds, writes the summary table, thresholds and figures |
| `configs/models.yaml` | training hyperparameters per model |
| `configs/*.yaml` | experiments: poison counts, seeds, trigger size, Neural Cleanse settings |
| `notebooks/kaggle_run.ipynb` | the Kaggle runner used for the reported results |
| `results/`, `logs/`, `figures/` | raw per-run results, run logs, generated tables and plots |
| `report/` | the report and its LaTeX source |

## Setup details worth knowing

- Trigger: 3x3 black/white checkerboard in the bottom right corner, pasted on the 32x32 CIFAR image
  (so about 21x21 px after the resize to 224). Target class 0 (airplane). Poisons are taken from the
  other 9 classes, and for one seed the poison sets are nested (the 10 poisons are the first 10 of the 25).
- Test set: a fixed 1,000 image subset is held out as the defender's clean data for Neural Cleanse; clean
  accuracy and ASR are measured on the other 9,000. ASR only uses images whose true class is not 0.
- Seeds 0, 1, 2 control the poison selection, head initialization, data order and augmentation.
  cudnn benchmark mode is on, so GPU runs are not bit-for-bit identical.
