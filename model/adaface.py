"""Minimal AdaFace (IR-50) face recognizer used as the target model for FreM.

This is a trimmed, self-contained copy of the IR backbone used in the paper.
Only the IR-50 configuration required by the demo is kept.

Pretrained weights: `adaface_ir50_ms1mv2.ckpt` from the official AdaFace repo
(https://github.com/mk-minchul/AdaFace). Place it under `ckpt/`.
"""
from collections import namedtuple

import torch
import torch.nn as nn
from torch.nn import (BatchNorm1d, BatchNorm2d, Conv2d, Dropout, Linear,
                      MaxPool2d, Module, PReLU, Sequential)


class Flatten(Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class BasicBlockIR(Module):
    """BasicBlock for the IRNet backbone."""

    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth))
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth))

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class Bottleneck(namedtuple('Block', ['in_channel', 'depth', 'stride'])):
    """A named tuple describing a ResNet block."""


def get_block(in_channel, depth, num_units, stride=2):
    return [Bottleneck(in_channel, depth, stride)] + \
           [Bottleneck(depth, depth, 1) for _ in range(num_units - 1)]


def get_blocks_ir50():
    return [
        get_block(in_channel=64, depth=64, num_units=3),
        get_block(in_channel=64, depth=128, num_units=4),
        get_block(in_channel=128, depth=256, num_units=14),
        get_block(in_channel=256, depth=512, num_units=3),
    ]


class Backbone(Module):
    """IR-50 backbone for 112x112 aligned faces."""

    def __init__(self, input_size=(112, 112)):
        super().__init__()
        assert input_size[0] == 112, "demo supports 112x112 aligned faces only"
        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False), BatchNorm2d(64), PReLU(64))
        output_channel = 512
        self.output_layer = Sequential(
            BatchNorm2d(output_channel), Dropout(0.4), Flatten(),
            Linear(output_channel * 7 * 7, 512),
            BatchNorm1d(512, affine=False))

        modules = []
        for block in get_blocks_ir50():
            for bt in block:
                modules.append(BasicBlockIR(bt.in_channel, bt.depth, bt.stride))
        self.body = Sequential(*modules)

    def forward(self, x):
        x = self.input_layer(x)
        for module in self.body:
            x = module(x)
        x = self.output_layer(x)
        norm = torch.norm(x, 2, 1, True)
        return torch.div(x, norm), norm


class AdaFace(nn.Module):
    """AdaFace IR-50 wrapper.

    forward(x) -> (l2-normalized 512-d embedding, feature norm)
    Input `x` is a face image in [-1, 1], shape (B, 3, 112, 112), RGB.
    """

    def __init__(self, ckpt_path):
        super().__init__()
        self.backbone = Backbone((112, 112))
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state = {k[6:]: v for k, v in checkpoint['state_dict'].items()
                 if k.startswith('model.')}
        self.backbone.load_state_dict(state)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.backbone(x)
