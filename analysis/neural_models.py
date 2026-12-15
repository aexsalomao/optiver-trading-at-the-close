"""Optiver snapshot, sequence, attention and peer encoders sharing one residual MLP."""

import torch  # ty: ignore[import-not-found]
from torch import Tensor, nn  # ty: ignore[import-not-found]
from torch.nn import functional as F  # ty: ignore[import-not-found]

CHANNELS = 15
WIDTH = 128
EMBED = 8
MODELS = ("mlp", "tcn", "attention", "gru", "graph")
ABLATIONS = ("no_id", "flat", "short", "pool", "weighted", "day", "reset", "random", "fixed")


def trailing(panel: Tensor, clock: Tensor, stock: Tensor, size: int, reset: bool = False) -> Tensor:
    offsets = torch.arange(1 - size, 1, device=panel.device)
    ticks = clock[:, None] + offsets
    local = (clock % 55)[:, None]
    age = torch.where(local >= 30, local - 30, local) if reset else local
    valid = age + offsets >= 0
    return panel[ticks.clamp_min(0), stock[:, None]] * valid.unsqueeze(-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(WIDTH, WIDTH),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class Temporal(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.length = 7 if kind == "short" else 55 if kind in ("day", "reset") else 15
        if kind == "flat":
            self.flatten = nn.Linear(CHANNELS * self.length, 64)
        elif kind in ("tcn", "short"):
            self.blocks = nn.ModuleList(
                [
                    nn.Conv1d(CHANNELS if i == 0 else 32, 32, 3, dilation=d)
                    for i, d in enumerate((1, 2, 4) if kind == "tcn" else (1, 2))
                ]
            )
            self.out = nn.Linear(32, 64)
        else:
            # The zero state is invariant to a prefix of zero padding.
            self.gru = nn.GRU(CHANNELS, 64, bias=False, batch_first=True)

    def forward(self, ctx: Tensor, clock: Tensor, stock: Tensor) -> Tensor:
        x = trailing(ctx, clock, stock, self.length, self.kind == "reset")
        if self.kind == "flat":
            return self.flatten(x.flatten(1))
        if self.kind in ("tcn", "short"):
            # Valid convolutions reduce precisely one receptive field to its last tick.
            x = x.transpose(1, 2)
            for layer in self.blocks:
                x = F.gelu(layer(x))
            return self.out(x[:, :, 0])
        _, state = self.gru(x)
        return state[0]


class Market(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.token = nn.Linear(CHANNELS + EMBED, 64)
        if kind == "attention":
            self.blocks = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        64, 4, 128, 0.1, activation="gelu", batch_first=True, norm_first=True
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.combine = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 64))

    def forward(self, ctx: Tensor, embedding: Tensor, weights: Tensor) -> Tensor:
        batch = ctx.shape[0]
        visible = ctx[:, :, -1].bool()
        h = self.token(torch.cat([ctx, embedding.expand(batch, -1, -1)], dim=2))
        if self.kind == "attention":
            for layer in self.blocks:
                h = layer(h, src_key_padding_mask=~visible)
            return h
        w = visible.float()
        if self.kind == "weighted":
            w = w * weights[None, :]
        z = (w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)).unsqueeze(-1)
        pooled = (h * z).sum(dim=1, keepdim=True).expand_as(h)
        return self.combine(torch.cat([h, pooled], dim=2))


class Graph(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.net = nn.Sequential(nn.Linear(CHANNELS + 2, 32), nn.GELU(), nn.Linear(32, 64))
        if kind == "fixed":
            self.project = nn.Linear(CHANNELS, 64, bias=False)

    def forward(
        self, ctx: Tensor, clock: Tensor, stock: Tensor, edges: Tensor, weights: Tensor
    ) -> Tensor:
        peer = ctx[clock[:, None], edges[stock]]
        w = weights[stock] * peer[:, :, -1]
        denom = w.abs().sum(1, keepdim=True).clamp_min(1e-8)
        if self.kind == "fixed":
            return self.project((peer * w.unsqueeze(-1)).sum(1) / denom)
        messages = self.net(torch.cat([peer, w.sign().unsqueeze(-1), w.abs().unsqueeze(-1)], -1))
        return (messages * w.abs().unsqueeze(-1)).sum(1) / denom


class AuctionNet(nn.Module):
    def __init__(self, kind: str, wide: int, numeric: int, categories: int, levels: int):
        super().__init__()
        self.kind = kind
        self.wide = wide
        self.stock = nn.Embedding(200, EMBED)
        self.nominal = nn.Embedding(levels, 2, padding_idx=0)
        self.base = nn.Linear(wide + EMBED, WIDTH)
        self.extra = (
            nn.Linear(numeric - wide + 2 * categories, WIDTH, bias=False)
            if numeric > wide
            else None
        )
        self.market = kind in ("attention", "pool", "weighted")
        self.temporal = kind in ("short", "tcn", "flat", "gru", "day", "reset")
        self.graph = kind in ("graph", "fixed", "random")
        if self.market:
            self.cross = Market(kind)
        if self.temporal:
            self.sequence = Temporal(kind)
        if self.graph:
            self.messages = Graph(kind)
        if self.market or self.temporal or self.graph:
            self.combine = nn.Linear(64, WIDTH, bias=False)
        self.head = nn.Sequential(
            Block(), Block(), Block(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1)
        )

    def forward(self, data, rows: Tensor, clocks: Tensor, local: Tensor) -> Tensor:
        idx = data.ids[rows]
        stock = idx % 200
        clock = idx // 200
        emb = self.stock(stock)
        if self.kind == "no_id":
            emb = emb * 0
        values = data.x[rows, : data.numeric]
        h = self.base(torch.cat([values[:, : self.wide], emb], dim=1))
        if self.extra is not None:
            codes = self.nominal(data.c[rows, : data.categories].int()).flatten(1)
            h = h + self.extra(torch.cat([values[:, self.wide :], codes], dim=1))
        if self.temporal:
            h = h + self.combine(self.sequence(data.ctx, clock, stock))
        if self.market:
            tokens = self.cross(data.ctx[clocks], self.stock.weight, data.w)
            h = h + self.combine(tokens[local, stock])
        if self.graph:
            edges = data.random if self.kind == "random" else data.edges
            h = h + self.combine(self.messages(data.ctx, clock, stock, edges, data.strength))
        return self.head(h).squeeze(1).float()
