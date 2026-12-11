
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from config import NUM_CLASSES


def build_resnet18(num_classes: int = NUM_CLASSES, dropout_p: float = 0.3,
                   pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    # Replace the 1000-class ImageNet head with a dropout + 8-class head.
    # Dropout stays as its own module so Stage 7 can switch it on at inference.
    in_features = model.fc.in_features           # 512
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )

    if freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith("fc."):
                p.requires_grad = False
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(4, 3, 64, 64)

    # Check 1: output shape is (batch, classes)
    model = build_resnet18(pretrained=True)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print("output shape:", tuple(out.shape))
    assert out.shape == (4, NUM_CLASSES)

    # Check 2: final feature map before global pooling at 64x64 input
    with torch.no_grad():
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        h = model.layer4(model.layer3(model.layer2(model.layer1(h))))
    print("layer4 feature map:", tuple(h.shape))
    assert h.shape[-2:] == (2, 2)

    # Check 3: pretrained weights are actually loaded (differ from random init)
    random_model = build_resnet18(pretrained=False)
    same = torch.equal(model.conv1.weight, random_model.conv1.weight)
    print("pretrained conv1 differs from random init:", not same)
    assert not same

    # Check 4: exactly one dropout layer, with the expected rate
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    print("dropout layers:", len(drops), "rate:", drops[0].p)
    assert len(drops) == 1 and drops[0].p == 0.3

    # Check 5: eval is deterministic, train is stochastic (required for MC Dropout)
    with torch.no_grad():
        a, b = model(x), model(x)
    assert torch.allclose(a, b)
    model.train()
    with torch.no_grad():
        c, d = model(x), model(x)
    assert not torch.allclose(c, d)
    print("eval deterministic and train stochastic: True")

    # Check 6: freezing the backbone reduces trainable parameters, fc stays trainable
    full = count_trainable(build_resnet18(freeze_backbone=False))
    frozen_model = build_resnet18(freeze_backbone=True)
    frozen = count_trainable(frozen_model)
    print(f"trainable parameters: full={full:,} frozen-backbone={frozen:,}")
    assert frozen < full
    assert all(p.requires_grad for p in frozen_model.fc.parameters())

    print("checks passed")