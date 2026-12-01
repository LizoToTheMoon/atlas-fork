
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(4, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class AtlasNet(nn.Module):
    """U-Net for learning detailed geographical terrain patterns."""

    def __init__(self, num_classes=10, in_channels=6):
        super().__init__()

        self.enc1 = DoubleConv(in_channels, 24)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(24, 48)
        self.pool2 = nn.MaxPool2d(2)

        self.middle = DoubleConv(48, 96)

        self.up2 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.dec2 = DoubleConv(96, 48)

        self.up1 = nn.ConvTranspose2d(48, 24, 2, stride=2)
        self.dec1 = DoubleConv(48, 24)

        self.output = nn.Conv2d(24, num_classes, 1)

    def forward(self, x):
        a = self.enc1(x)

        b = self.enc2(self.pool1(a))

        c = self.middle(self.pool2(b))

        d = self.dec2(
            torch.cat([self.up2(c), b], dim=1)
        )

        e = self.dec1(
            torch.cat([self.up1(d), a], dim=1)
        )

        return self.output(e)
