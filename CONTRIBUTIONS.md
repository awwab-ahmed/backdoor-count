# Contributions

| Component | Origin | What I changed |
|---|---|---|
| Pretrained ResNet18 weights | torchvision (`ResNet18_Weights.IMAGENET1K_V1`) | Unmodified, new 10-class head |
| Pretrained DeiT-Small weights | timm (`deit_small_patch16_224`) | Unmodified, new 10-class head |
| Poisoning, training and evaluation code (`bdc/data.py`, `bdc/train.py`, `bdc/run.py`) | Mine | New |
| Spectral Signatures (`bdc/detect.py`) | Mine, written from Tran et al. 2018 | New implementation |
| Activation Clustering (`bdc/detect.py`) | Mine, written from Chen et al. 2019 | PCA instead of ICA |
| Neural Cleanse (`bdc/detect.py`) | Mine, written from Wang et al. 2019; optimizer settings follow the paper (Adam, lr 0.1, betas 0.5/0.9) | Shorter optimization (100 steps per class) and a simplified lambda schedule |
| Poison count sweep, ablations and analysis (`configs/`, `bdc/analyze.py`) | Mine | New |

Change from the proposal: the proposal planned to adapt the detector code from BackdoorBench
(github.com/SCLBD/BackdoorBench). Their detectors are built around their own data loaders and 32x32 models, so
following the fallback in the proposal I wrote short versions of the detectors myself instead. No BackdoorBench
code is included in this repository.

AI tool declaration: I used Claude (Anthropic) as a coding assistant to write and debug the code in this
repository and to help draft the report and slides. The experimental design and the choice of ablations come
from my proposal, and all reported numbers come from my own runs of this code.
