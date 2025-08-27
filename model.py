#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from thop import profile
from mamba_ssm import Mamba
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GambaCell(nn.Module):
    def __init__(self, n_dims, height, width):
        super().__init__()
        self.n_dims = n_dims
        self.rel_h = nn.Parameter(torch.randn([1, n_dims, 1, height]), requires_grad=True)
        self.rel_w = nn.Parameter(torch.randn([1, n_dims, width, 1]), requires_grad=True)
        self.mamba_block = Mamba(d_model=n_dims, d_state=64, d_conv=4, expand=2)
        self.gate = nn.Sequential(
            nn.Conv1d(n_dims, n_dims, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)
        rel_h = F.interpolate(self.rel_h, size=(H), mode='bilinear', align_corners=False)
        rel_w = F.interpolate(self.rel_w, size=(W), mode='bilinear', align_corners=False)
        position = (rel_h + rel_w).reshape(1, C, H * W).expand(B, -1, -1).permute(0, 2, 1)
        x_flat = x_flat + position
        context = self.gate(x_flat.permute(0, 2, 1)).permute(0, 2, 1)
        x_mamba = self.mamba_block(x_flat)
        out = (x_mamba * context).permute(0, 2, 1).view(B, C, H, W)
        return out

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, gamba=False, resolution=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        if not gamba:
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv2 = GambaCell(planes, height=int(resolution[1]), width=int(resolution[0]))

        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Identity()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=1000, resolution=(224, 224)):
        super().__init__()
        self.in_planes = 64
        self.resolution = list(resolution)

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if self.conv1.stride[0] == 2: self.resolution[0] //= 2
        if self.conv1.stride[1] == 2: self.resolution[1] //= 2

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        if self.maxpool.stride == 2:
            self.resolution[0] //= 2
            self.resolution[1] //= 2

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, gamba=False, resolution=self.resolution[:])
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, gamba=False, resolution=self.resolution[:])
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, gamba=False, resolution=self.resolution[:])
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, gamba=True, resolution=self.resolution[:])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512 * block.expansion, num_classes)
        )

    def _make_layer(self, block, planes, num_blocks, stride=1, gamba=False, resolution=None):
        if resolution is None: resolution = self.resolution[:]
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, gamba, resolution))
            if s == 2:
                resolution[0] //= 2
                resolution[1] //= 2
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

def ResNet18(num_classes=1000, resolution=(224, 224)):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, resolution=resolution)

def main():
    x = torch.randn([1, 3, 224, 224]).to(device)
    model = ResNet18(num_classes=1000).to(device)

    flops, params = profile(model, inputs=(x,))
    print(f"Total FLOPs: {flops / 1e9:.2f} GFLOPs")
    print(f"Total Parameters: {params / 1e6:.2f} M")

if __name__ == "__main__":
    main()