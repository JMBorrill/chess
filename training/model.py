import torch
import torch.nn as nn

from encoding import PLANES


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(x + y)


class JoshNet(nn.Module):
    """Small residual policy net (~0.5M params, ~2 MB fp32).

    Move head is bilinear: every square gets a "from" query and a "to" key,
    logit(from, to) = <q_from, k_to>. That yields all 4096 from/to logits
    with very few parameters, which keeps the model small and fast enough
    for phones (a few ms per position in WASM).
    """

    def __init__(self, blocks: int = 6, channels: int = 64, head_dim: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.q = nn.Conv2d(channels, head_dim, 1)
        self.k = nn.Conv2d(channels, head_dim, 1)
        self.scale = head_dim ** -0.5

    def forward(self, x):  # x: [B, 18, 8, 8]
        h = self.tower(self.stem(x))
        q = self.q(h).flatten(2)  # [B, d, 64]
        k = self.k(h).flatten(2)  # [B, d, 64]
        logits = torch.bmm(q.transpose(1, 2), k) * self.scale  # [B, 64 from, 64 to]
        return logits.flatten(1)  # [B, 4096], index = from*64 + to
