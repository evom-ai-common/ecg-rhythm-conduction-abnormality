import logging
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


class SEBlock1D(nn.Module):
    """Squeeze-and-excitation block for 1D signals."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=2)).unsqueeze(2)
        return x * w


class BasicBlock1D(nn.Module):
    """Basic ResNet block for 1D signals with an SE block."""

    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)

        self.downsample = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + identity)


class ECGResNet(nn.Module):
    """1D SE-ResNet applied independently per lead, aggregated by average pooling.

    Input:  [B, num_leads, T]
    Output: [B, num_classes] logits
    """

    def __init__(self, num_classes: int, block=BasicBlock1D,
                 layers: List[int] = [3, 4, 6, 3], in_channels: int = 12):
        super().__init__()
        self.num_leads = in_channels
        self.num_classes = num_classes

        self.in_channels = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(self, block, out_ch: int, blocks: int, stride: int = 1) -> nn.Sequential:
        layers = [block(self.in_channels, out_ch, stride)]
        self.in_channels = out_ch * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_ch))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_leads, seq_len = x.size()

        # Encode each lead independently with the shared backbone.
        x = x.view(batch_size * num_leads, 1, seq_len)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)     # [B*L, D]

        features = x.view(batch_size, num_leads, -1)  # [B, L, D]
        pooled = features.mean(dim=1)                 # [B, D] average over leads
        return self.fc(pooled)                        # [B, K]

    def load_backbone(self, checkpoint_path: str) -> None:
        """Load matching backbone weights from a checkpoint, ignoring the classifier."""
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        if "model" in state_dict:
            state_dict = state_dict["model"]
        filtered = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        logging.info(f"[Finetune] Loaded backbone from {checkpoint_path}")
        logging.info(f"[Finetune] Missing: {len(missing)} | Unexpected: {len(unexpected)}")


ARCHITECTURES = {
    "resnet18": [2, 2, 2, 2],
    "resnet34": [3, 4, 6, 3],
}


def get_model(config: DictConfig, num_classes: int) -> ECGResNet:
    """Factory: build the ECG SE-ResNet from config.model.arch (default resnet34)."""
    arch = config.model.arch
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {arch}. Available: {list(ARCHITECTURES)}")
    return ECGResNet(num_classes=num_classes, block=BasicBlock1D, layers=ARCHITECTURES[arch])
