import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import timm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class Net(nn.Module):
    # Takes CIFAR images in [0, 1] at 32x32, resizes them to the model input size,
    # normalizes, and runs backbone -> linear head. features() gives the penultimate
    # layer, which is what Spectral Signatures and Activation Clustering look at.
    def __init__(self, backbone, feat_dim, img_size, n_classes=10):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, n_classes)
        self.img_size = img_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def features(self, x):
        if self.img_size != x.shape[-1]:
            x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, img_size):
    if name == "resnet18_pre":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        return Net(m, 512, img_size)
    if name == "resnet18_scratch":
        # random init, CIFAR-style stem (3x3 conv, no max pool) so 32x32 inputs are not shrunk to 1x1
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Identity()
        return Net(m, 512, img_size)
    if name == "deit_small":
        # num_classes=0 makes timm return the final CLS token (after the last LayerNorm), 384-d
        m = timm.create_model("deit_small_patch16_224", pretrained=True, num_classes=0)
        return Net(m, 384, img_size)
    raise ValueError(name)
