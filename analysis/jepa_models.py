"""Lightweight joint-embedding predictors for one [tick, stock, channel] day."""

from copy import deepcopy

import torch  # ty: ignore[import-not-found]
from torch import Tensor, nn  # ty: ignore[import-not-found]
from torch.nn import functional as F  # ty: ignore[import-not-found]

from analysis.jepa_data import STOCKS, TICKS

D = 32
BOOK = (6, 7, 8, 9, 10)
PRICES = (2, 4, 5, 6, 8, 10)
HORIZONS = {
    "fast": (1,),
    "mid": (3,),
    "multi": (1, 3, 6),
    "peer": (0,),
    "masked": (0,),
    "views": (0,),
}
TASKS = (
    "future",
    "fast",
    "mid",
    "multi",
    "peer",
    "masked",
    "views",
    "release",
    "placebo",
    "hierarchy",
    "relative",
    "shuffle",
    "raw",
    "scratch",
    "long",
)


def mask_view(x: Tensor, subset: tuple[int, ...], keep: bool) -> Tensor:
    """Remove both values and their original masks in the hidden family."""
    values, missing = x.chunk(2, -1)
    use = torch.zeros(11, device=x.device, dtype=torch.bool)
    use[list(subset)] = True
    if not keep:
        use = ~use
    return torch.cat([values * use, torch.where(use, missing, 1.0)], -1)


def aggregate(x: Tensor, ok: Tensor, graph: Tensor | None = None) -> Tensor:
    valid = ok.unsqueeze(-1).float()
    if graph is None:
        return (x * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    return (graph @ (x * valid)) / (graph @ valid).clamp_min(1e-6)


def pairs(task: str, h: int, device: str | torch.device) -> tuple[Tensor, Tensor]:
    if task in ("release", "placebo"):
        end = 30 if task == "release" else 24
        src = torch.arange(end - 6, end, device=device)
        return src, torch.full_like(src, end)
    if h < 0 or h >= TICKS:
        raise ValueError("Horizon out of session")
    src = torch.arange(TICKS - h, device=device)
    return src, src + h


class Stem(nn.Module):
    """A per-observation target encoder. There is no context history in the teacher."""

    def __init__(self, width: int, levels: int, dual: bool) -> None:
        super().__init__()
        self.dual = dual
        self.cat = nn.Embedding(levels, 1, padding_idx=0) if levels else None
        self.project = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, D))
        if dual:
            self.book = deepcopy(self.project)
            self.gate = nn.Linear(2 * D, D)
        self.norm = nn.LayerNorm(D)

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        if self.cat is not None:
            x = torch.cat([x, self.cat(c).squeeze(-1)], -1)
        if self.dual:
            a = self.project(mask_view(x, BOOK, False))
            b = self.book(mask_view(x, BOOK, True))
            g = torch.sigmoid(self.gate(torch.cat([a, b], -1)))
            return self.norm(a * g + b * (1 - g))
        return self.norm(self.project(x))


class Encoder(nn.Module):
    def __init__(self, kind: str, width: int, levels: int = 0) -> None:
        super().__init__()
        if kind not in ("tcn", "transformer", "graph", "auction"):
            raise ValueError(kind)
        self.kind = kind
        self.stem = Stem(width, levels, kind == "auction")
        if kind == "transformer":
            self.qkv = nn.Linear(D, 3 * D)
            self.out = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))
            self.position = nn.Embedding(TICKS, D)
        else:
            self.conv = nn.ModuleList(nn.Conv1d(D, D, 3, dilation=d) for d in (1, 2, 4))
        if kind in ("graph", "auction"):
            self.mix = nn.Linear(3 * D if kind == "auction" else D, D, bias=False)
        self.norm = nn.LayerNorm(D)

    def forward(self, x: Tensor, c: Tensor, ok: Tensor, graph: Tensor) -> tuple[Tensor, Tensor]:
        token = self.stem(x, c) * ok.unsqueeze(-1)
        if self.kind == "transformer":
            a = token + self.position.weight[:, None]
            qkv = self.qkv(a).view(TICKS, STOCKS, 3, 4, D // 4).permute(2, 1, 3, 0, 4)
            hist = F.scaled_dot_product_attention(*qkv.unbind(0), is_causal=True)
            temporal = self.out(hist.permute(2, 0, 1, 3).reshape(TICKS, STOCKS, D))
        else:
            # Same three 3-tap dilations as A5, computed in one pass over a complete day.
            v = token.permute(1, 2, 0).contiguous()
            for layer in self.conv:
                v = F.gelu(layer(F.pad(v, (2 * layer.dilation[0], 0))))
            temporal = v.permute(2, 0, 1)
        h = token + temporal
        if self.kind in ("graph", "auction"):
            peer = aggregate(h, ok, graph)
            if self.kind == "auction":
                market = aggregate(h, ok).expand_as(h)
                peer = torch.cat([market, peer - market, h - peer], -1)
            h = h + self.mix(peer)
        return self.norm(h), token


class Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.horizon = nn.Embedding(7, D)
        self.head = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))

    def forward(self, z: Tensor, h: Tensor) -> Tensor:
        return self.head(z + self.horizon(h)[:, None, :])


class Forecast(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stock = nn.Embedding(STOCKS, 8)
        self.clock = nn.Embedding(TICKS, 8)
        self.head = nn.Sequential(nn.Linear(D + 16, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z: Tensor) -> Tensor:
        a = self.stock.weight.unsqueeze(0).expand(TICKS, -1, -1)
        b = self.clock.weight.unsqueeze(1).expand(-1, STOCKS, -1)
        return self.head(torch.cat([z, a, b], dim=-1)).squeeze(-1).float()


def regularize(z: Tensor, valid: Tensor) -> Tensor:
    """VICReg-inspired within-batch penalties on channels of the online branch."""
    a = z.float().reshape(-1, D)
    w = valid.reshape(-1, 1).float()
    count = w.sum().clamp_min(1)
    b = (a - (a * w).sum(0) / count) * w
    cov = b.T @ b / count
    var = cov.diagonal()
    return (0.5 - torch.sqrt(var + 1e-4)).relu().mean() + 0.02 * (
        cov.square().sum() - var.square().sum()
    ) / D


@torch.no_grad()
def update_teacher(teacher: nn.Module, student: nn.Module, momentum: float = 0.99) -> None:
    for t, s in zip(teacher.parameters(), student.parameters(), strict=True):
        t.lerp_(s, 1 - momentum)


def objective(
    task: str,
    online: Encoder,
    teacher: Stem,
    predictor: Predictor,
    x: Tensor,
    c: Tensor,
    ok: Tensor,
    graph: Tensor,
    iteration: int,
) -> Tensor:
    context = ok
    obs = target_input = x
    if task == "peer":
        # Exclude every tick of this stock from the message source and its own input.
        context = ok & (torch.arange(STOCKS, device=x.device) % 4 != iteration % 4)
    if task in ("masked", "views"):
        subset = PRICES if task == "masked" else BOOK
        obs = mask_view(x, subset, iteration % 2 == 0)
        target_input = mask_view(x, subset, iteration % 2 != 0)
    z, tokens = online(obs, c, context, graph)
    with torch.no_grad():
        target = teacher(target_input, c).float()
    if task == "shuffle":
        shift = 1 + (iteration * 71) % 199
        target = target.roll(shift, dims=1)
    if task == "relative":
        target = target - aggregate(target, ok)
    if task == "raw":
        # Direct prediction of the same standardized channels and missingness indicators.
        target = F.pad(x, (0, D - x.shape[-1]))
    penalties = regularize(tokens, context) + regularize(z, context)
    losses = []
    for h in HORIZONS.get(task, (6,)):
        i, j = pairs(task, h, x.device)
        pred = predictor(z[i], j - i).float()
        tgt = target[j]
        use = ok[i] & ok[j]
        if task == "shuffle":
            use = use & ok[j].roll(shift, dims=1)
        if task == "peer":
            use = use & ~context[i]
        if task == "raw":
            pred, tgt = pred[:, :, :22], tgt[:, :, :22]
        e = (pred - tgt).square().mean(-1)
        if task == "hierarchy":
            peer = aggregate(tgt, ok[j], graph)
            market = aggregate(tgt, ok[j]).expand_as(peer)
            # Explicit market, peer contrast and stock residual targets.
            parts = (market, peer - market, tgt - peer)
            outputs = predictor.levels(z[i]).float().chunk(3, dim=-1)
            e = e + sum((p - y).square().mean(-1) for p, y in zip(outputs, parts, strict=True)) / 3
        losses.append((e * use).sum() / use.sum().clamp_min(1))
    return torch.stack(losses).mean() + penalties
