# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

import torch
from torch import nn

from .block import C3k, C3k2
from .conv import Conv


class ModulatedDCNv2(nn.Module):
    """A stride-one 3x3 deformable convolution with one modulated offset group."""

    def __init__(self, c1, c2, groups=1):
        super().__init__()
        from torchvision.ops import DeformConv2d

        self.offset_mask = nn.Conv2d(c1, 27, 3, padding=1)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)
        self.dcn = DeformConv2d(c1, c2, 3, padding=1, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = Conv.default_act

    def forward(self, x):
        offset, mask = self.offset_mask(x).split((18, 9), dim=1)
        # Use the kernel's weight dtype explicitly, including FP32 accumulation under training AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtype = self.dcn.weight.dtype
            y = self.dcn(x.to(dtype), offset.to(dtype), mask.to(dtype).sigmoid())
        return self.act(self.bn(y))


class C3k2DCNv2(C3k2):
    """Replace the second 3x3 convolution of each C3k2 bottleneck with DCNv2."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        for block in self.m:
            for bottleneck in block.m if isinstance(block, C3k) else (block,):
                conv = bottleneck.cv2.conv
                bottleneck.cv2 = ModulatedDCNv2(conv.in_channels, conv.out_channels, conv.groups)


class LSKA(nn.Module):
    """Large separable kernel attention with the paper's 23-pixel setting and identity initialization."""

    def __init__(self, channels):
        super().__init__()
        self.horizontal = nn.Conv2d(channels, channels, (1, 5), padding=(0, 2), groups=channels)
        self.vertical = nn.Conv2d(channels, channels, (5, 1), padding=(2, 0), groups=channels)
        self.dilated_horizontal = nn.Conv2d(
            channels, channels, (1, 7), padding=(0, 9), dilation=(1, 3), groups=channels
        )
        self.dilated_vertical = nn.Conv2d(
            channels, channels, (7, 1), padding=(9, 0), dilation=(3, 1), groups=channels
        )
        self.projection = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.ones_(self.projection.bias)

    def forward(self, x):
        attention = self.vertical(self.horizontal(x))
        attention = self.dilated_vertical(self.dilated_horizontal(attention))
        return x * self.projection(attention)
