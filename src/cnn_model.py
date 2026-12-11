
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool. Halves the spatial resolution."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 8, dropout_p: float = 0.3, img_size: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 128),
        )
        # Four 2x poolings reduce 64 -> 4, so the flattened size is 128 * 4 * 4.
        feat_dim = 128 * (img_size // 16) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),   # kept as its own module for Stage 7
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = CustomCNN(num_classes=8, dropout_p=0.3, img_size=64)
    x = torch.randn(4, 3, 64, 64)

    # Check 1: output shape is (batch, classes)
    model.eval()
    with torch.no_grad():
        out = model(x)
    print("output shape:", tuple(out.shape))
    assert out.shape == (4, 8), out.shape

    # Check 2: parameter count (trainable)
    print("trainable parameters:", count_parameters(model))

    # Check 3: exactly one dropout layer, with the expected rate
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    print("dropout layers:", len(drops), "rate:", drops[0].p)
    assert len(drops) == 1 and drops[0].p == 0.3

    # Check 4: eval mode is deterministic (dropout off)
    with torch.no_grad():
        out_a = model(x)
        out_b = model(x)
    assert torch.allclose(out_a, out_b), "eval mode should be deterministic"
    print("eval mode deterministic: True")

    # Check 5: train mode is stochastic (dropout on), which Stage 7 depends on
    model.train()
    with torch.no_grad():
        out_c = model(x)
        out_d = model(x)
    assert not torch.allclose(out_c, out_d), "train mode should vary because of dropout"
    print("train mode stochastic: True")

    print("checks passed")