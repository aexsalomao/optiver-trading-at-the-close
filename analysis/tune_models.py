"""Five fixed optimization and capacity profiles for the original Optiver encoders."""

from dataclasses import dataclass

import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]

from analysis.neural_models import CHANNELS, MODELS, trailing


@dataclass(frozen=True)
class Profile:
    width: int
    blocks: int
    activation: str
    dropout: float
    peak: float
    decay: float
    schedule: str
    epochs: int
    embedding: int
    categorical: int
    # TCN channels and dilations, GRU hidden size/layers/history, attention heads,
    # peer degree and message depth vary independently of the residual head.
    conv: int
    dilations: tuple[int, ...]
    hidden: int
    layers: int
    history: int
    heads: int
    attention: int
    degree: int
    messages: int


PROFILES = {
    "A": Profile(
        128, 3, "gelu", 0.10, 0.001, 0.01, "onecycle", 5, 8, 2, 32, (1, 2, 4), 64, 1, 15, 4, 2, 8, 2
    ),
    "B": Profile(
        96, 2, "silu", 0.06, 0.0016, 0.003, "cosine", 6, 8, 2, 24, (1, 2), 48, 1, 7, 3, 1, 4, 1
    ),
    "C": Profile(
        192,
        3,
        "gelu",
        0.18,
        0.0007,
        0.02,
        "onecycle",
        7,
        16,
        3,
        48,
        (1, 2, 4),
        96,
        1,
        25,
        6,
        2,
        12,
        2,
    ),
    "D": Profile(
        128,
        4,
        "relu",
        0.15,
        0.0009,
        0.015,
        "linear",
        8,
        12,
        2,
        32,
        (1, 2, 4, 8),
        64,
        2,
        31,
        4,
        3,
        16,
        3,
    ),
    "E": Profile(
        160,
        3,
        "silu",
        0.25,
        0.0012,
        0.04,
        "cosine",
        8,
        16,
        2,
        40,
        (1, 2, 3, 4),
        80,
        2,
        15,
        5,
        2,
        6,
        2,
    ),
}
ACT = {"gelu": nn.GELU, "silu": nn.SiLU, "relu": nn.ReLU}


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, c.width),
            ACT[c.activation](),
            nn.Dropout(c.dropout),
            nn.Linear(c.width, c.width),
        )

    def forward(self, x):
        return x + self.block(x)


class Sequence(nn.Module):
    def __init__(self, kind, c):
        super().__init__()
        self.tcn = kind == "tcn"
        if self.tcn:
            self.length = 1 + 2 * sum(c.dilations)
            layers = []
            for i, d in enumerate(c.dilations):
                layers.extend(
                    [
                        nn.Conv1d(c.conv if i else CHANNELS, c.conv, 3, dilation=d),
                        ACT[c.activation](),
                    ]
                )
            self.encoder = nn.Sequential(*layers)
            self.out = nn.Linear(c.conv, c.hidden)
        else:
            self.length = c.history
            self.encoder = nn.GRU(
                CHANNELS,
                c.hidden,
                num_layers=c.layers,
                bias=False,
                dropout=c.dropout if c.layers > 1 else 0.0,
                batch_first=True,
            )

    def forward(self, ctx, clock, stock):
        x = trailing(ctx, clock, stock, self.length)
        if self.tcn:
            return self.out(self.encoder(x.transpose(1, 2)).squeeze(2))
        _, state = self.encoder(x)
        return state[-1]


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.token = nn.Linear(CHANNELS + c.embedding, c.hidden)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    c.hidden,
                    c.heads,
                    2 * c.hidden,
                    c.dropout,
                    activation=ACT[c.activation](),
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(c.attention)
            ]
        )

    def forward(self, ctx, embedding):
        valid = ctx[:, :, -1].bool()
        h = self.token(torch.cat([ctx, embedding.expand(len(ctx), -1, -1)], 2))
        for layer in self.blocks:
            h = layer(h, src_key_padding_mask=~valid)
        return h


class Peers(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.degree = c.degree
        layers = []
        dim = CHANNELS + 2
        for _ in range(c.messages - 1):
            layers.extend([nn.Linear(dim, c.conv), ACT[c.activation]()])
            dim = c.conv
        layers.append(nn.Linear(dim, c.hidden))
        self.net = nn.Sequential(*layers)

    def forward(self, data, clock, stock):
        peers = data.edges[stock, : self.degree]
        x = data.ctx[clock[:, None], peers]
        w = data.strength[stock, : self.degree] * x[:, :, -1]
        messages = self.net(torch.cat([x, w.sign().unsqueeze(-1), w.abs().unsqueeze(-1)], 2))
        a = w.abs() / w.abs().sum(1, keepdim=True).clamp_min(1.0e-8)
        return (messages * a.unsqueeze(-1)).sum(1)


class TunedNet(nn.Module):
    def __init__(self, kind, c, wide, numeric, cats, levels):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(kind)
        self.kind = kind
        self.wide = wide
        self.stock = nn.Embedding(200, c.embedding)
        self.nominal = nn.Embedding(levels, c.categorical, padding_idx=0)
        self.base = nn.Linear(wide + c.embedding, c.width)
        self.extra = nn.Linear(numeric - wide + cats * c.categorical, c.width, bias=False)
        if kind in ("tcn", "gru"):
            self.encoder = Sequence(kind, c)
        if kind == "attention":
            self.encoder = Attention(c)
        if kind == "graph":
            self.encoder = Peers(c)
        if kind != "mlp":
            self.combine = nn.Linear(c.hidden, c.width, bias=False)
        self.head = nn.Sequential(
            *(Residual(c) for _ in range(c.blocks)), nn.LayerNorm(c.width), nn.Linear(c.width, 1)
        )

    def forward(self, data, x, codes, ids, clocks, local):
        clock, stock = ids // 200, ids % 200
        emb = self.stock(stock)
        z = self.nominal(codes.int()).flatten(1)
        h = self.base(torch.cat([x[:, : self.wide], emb], 1))
        h = h + self.extra(torch.cat([x[:, self.wide :], z], 1))
        if self.kind in ("tcn", "gru"):
            h = h + self.combine(self.encoder(data.ctx, clock, stock))
        elif self.kind == "attention":
            tokens = self.encoder(data.ctx[clocks], self.stock.weight)
            h = h + self.combine(tokens[local, stock])
        elif self.kind == "graph":
            h = h + self.combine(self.encoder(data, clock, stock))
        return self.head(h).squeeze(1).float()
