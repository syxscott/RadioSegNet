# -*- coding: utf-8 -*-
"""模型定义：U-Net（单头）/ MultiHeadUNet（按 task_group 拆头）/ 属性分类头。

**为什么要拆头**：v2 实测 17 类一个头只有 4 类 IoU>0（shell/spine/ignore_region/
shell_boundary），其余 12 类全是 0。根因是这 17 类不是一个层级：
  core_instance 6 类（1 per specimen，本质是实例）
  zone 4 类（嵌套在 core 内部，pseudothorax ⊂ apical_portion）
  line 3 类（折线，像素极少）
  region 2 类（多实例小目标，pore 中位面积仅 69 px）
  boundary 1 类（shell 的派生表示）
  stuff 1 类（ignore_region，占 train 标注 40.2%）
把它们塞进一个 softmax 头，等于让 396 倍不平衡 + 5 个层级互相抢梯度。
拆头后每个头只解自己那一层，互不干扰。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """4 层 U-Net，base=32；输入 1 通道灰度，输出 n_cls 通道。"""

    def __init__(self, n_cls, base=32, in_ch=1):
        super().__init__()
        b = base
        self.d1 = DoubleConv(in_ch, b)
        self.d2 = DoubleConv(b, b * 2)
        self.d3 = DoubleConv(b * 2, b * 4)
        self.d4 = DoubleConv(b * 4, b * 8)
        self.bn = DoubleConv(b * 8, b * 16)
        self.u4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.c4 = DoubleConv(b * 16, b * 8)
        self.u3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.c3 = DoubleConv(b * 8, b * 4)
        self.u2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.c2 = DoubleConv(b * 4, b * 2)
        self.u1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.c1 = DoubleConv(b * 2, b)
        self.head = nn.Conv2d(b, n_cls, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x1 = self.d1(x); x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2)); x4 = self.d4(self.pool(x3))
        xb = self.bn(self.pool(x4))
        y4 = self.c4(torch.cat([self.u4(xb), x4], 1))
        y3 = self.c3(torch.cat([self.u3(y4), x3], 1))
        y2 = self.c2(torch.cat([self.u2(y3), x2], 1))
        y1 = self.c1(torch.cat([self.u1(y2), x1], 1))
        return self.head(y1)


class MultiHeadUNet(nn.Module):
    """共享编码器 + 每个 task_group 一个解码器。

    heads: dict(name -> n_cls)，例如
      {'core': 7, 'zone': 5, 'line': 4, 'region': 3, 'boundary': 2, 'stuff': 2}
    （每个头都含 background，所以 n_cls = 该类数 + 1）
    """

    def __init__(self, heads, base=32, in_ch=1):
        super().__init__()
        b = base
        self.heads_spec = dict(heads)
        self.d1 = DoubleConv(in_ch, b)
        self.d2 = DoubleConv(b, b * 2)
        self.d3 = DoubleConv(b * 2, b * 4)
        self.d4 = DoubleConv(b * 4, b * 8)
        self.bn = DoubleConv(b * 8, b * 16)
        self.pool = nn.MaxPool2d(2)
        # 每个头一套解码器
        self.dec = nn.ModuleDict()
        for name, n_cls in heads.items():
            self.dec[name] = nn.ModuleDict({
                "u4": nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2),
                "c4": DoubleConv(b * 16, b * 8),
                "u3": nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2),
                "c3": DoubleConv(b * 8, b * 4),
                "u2": nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2),
                "c2": DoubleConv(b * 4, b * 2),
                "u1": nn.ConvTranspose2d(b * 2, b, 2, stride=2),
                "c1": DoubleConv(b * 2, b),
                "head": nn.Conv2d(b, n_cls, 1),
            })

    def _decode(self, name, x1, x2, x3, x4, xb):
        d = self.dec[name]
        y4 = d["c4"](torch.cat([d["u4"](xb), x4], 1))
        y3 = d["c3"](torch.cat([d["u3"](y4), x3], 1))
        y2 = d["c2"](torch.cat([d["u2"](y3), x2], 1))
        y1 = d["c1"](torch.cat([d["u1"](y2), x1], 1))
        return d["head"](y1)

    def forward(self, x):
        x1 = self.d1(x); x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2)); x4 = self.d4(self.pool(x3))
        xb = self.bn(self.pool(x4))
        return {name: self._decode(name, x1, x2, x3, x4, xb) for name in self.heads_spec}


class AttrNet(nn.Module):
    """共享卷积主干 + 多个属性头（每个头一个分类任务）。

    **v5 修复**：主干末尾原来是 `AdaptiveAvgPool2d(1)`，它把 letterbox 补零区
    （占 32.8% 像素）也当特征一起平均进去了 —— 补零区恒为 0，等于给每个样本
    的特征向量掺了三分之一的零。现在改成**掩膜平均池化**，只对有效像素求均值。
    调用方必须传 `valid`（letterbox 有效区）。**3 维 [N,H,W] 与 4 维
    [N,1,H,W] 都接受** —— AttrDS 逐样本返回 [H,W]，DataLoader 批成 [N,H,W]，
    这是训练时的真实形状。
    """

    def __init__(self, heads, width=32):
        super().__init__()
        w = width
        self.body = nn.Sequential(
            DoubleConv(1, w), nn.MaxPool2d(2),
            DoubleConv(w, w * 2), nn.MaxPool2d(2),
            DoubleConv(w * 2, w * 4), nn.MaxPool2d(2),
            DoubleConv(w * 4, w * 8))
        self.heads = nn.ModuleDict({k: nn.Linear(w * 8, v) for k, v in heads.items()})

    def forward(self, x, valid=None):
        z = self.body(x)                       # [N, w*8, h', w']
        if valid is None:
            z = z.mean(dim=(2, 3))
        else:
            v = valid.float()
            # AttrDS 逐样本返回 [H,W]，DataLoader 批成 [N,H,W]（3 维）；
            # 直接传 [N,1,H,W]（4 维）也允许。**两种都要能吃**，
            # 否则 unsqueeze 会多加一维，F.interpolate 直接报错。
            if v.dim() == 3:
                v = v.unsqueeze(1)
            v = F.interpolate(v, size=z.shape[-2:], mode="nearest")
            z = (z * v).sum(dim=(2, 3)) / v.sum(dim=(2, 3)).clamp(min=1.0)
        return {k: h(z) for k, h in self.heads.items()}
