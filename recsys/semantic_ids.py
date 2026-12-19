"""Semantic IDs: a few codes per item, computed from its text vector.

TIGER needs items whose text is alike to share their first codes (step 8
showed that nearest text vectors share a category 64.6% of the time). Each
tokenizer turns the 12,101 item vectors into `levels` codes, coarse to fine,
and adds one more code that tells apart items whose codes collide (the
paper's Section 3.1, "Handling collisions").

`SemanticIdTokenizer.fit` is a template method: a subclass writes only
`quantize`, which turns vectors into `levels` codes per item; the collision
code, the lookups in both directions and the prefix tree that constrains
TIGER's beam search are shared.
"""

import logging
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence

import torch
from torch import nn

from recsys.config import RQVAEConfig, SemanticIdConfig
from recsys.decorators import seeded, timed

logger = logging.getLogger(__name__)


class SemanticIdTokenizer(ABC):
    """Gives every item a Semantic ID and finds the item behind an ID.

    An ID has `levels + 1` codes: `levels` from `quantize`, then a collision
    code that numbers the items sharing those codes 0, 1, 2, ... in item-id
    order (0 for an item whose codes are its own).

    Attributes:
        config: Number of levels and codes per level.
        codes: `(n_items, levels + 1)` long tensor, row `j` is item `j`'s ID;
            `None` until `fit`.
        sizes: How many values each code can take: `codebook_size` for the
            first `levels` codes, then the most items that share one set of
            codes.
        children: The prefix tree as one table per code position (see
            `prefix_tree`).
        stats: Numbers about the last `fit`: items whose codes collide, the
            largest group, and the codes used at each level.
    """

    def __init__(self, config: SemanticIdConfig | None = None) -> None:
        self.config = config or SemanticIdConfig()
        self.codes: torch.Tensor | None = None
        self.sizes: tuple[int, ...] = ()
        self.children: list[torch.Tensor] = []
        self.stats: dict[str, int | list[int]] = {}
        self._items: dict[tuple[int, ...], int] = {}

    @property
    def fitted(self) -> bool:
        """Whether `fit` has run."""
        return self.codes is not None

    @timed
    def fit(self, embeddings: torch.Tensor) -> None:
        """Learn the codebooks from the item vectors and give each item its ID.

        Args:
            embeddings: One row per item, `(n_items, 768)` from step 8.

        Raises:
            ValueError: If `quantize` returns the wrong shape or a code out of
                range (see `set_codes`).
        """
        with seeded(self.config.seed):
            codes = self.quantize(embeddings.float())
        if len(codes) != len(embeddings):
            raise ValueError(
                f"quantize returned {len(codes)} rows for {len(embeddings)} items"
            )
        self.set_codes(codes)

    def set_codes(self, codes: torch.Tensor) -> None:
        """Give each item these codes (as `quantize` returns them); build lookups.

        `fit` ends here; a saved run calls it directly to get the same IDs back
        without fitting again.

        Args:
            codes: `(n_items, levels)` integer tensor.

        Raises:
            ValueError: If `codes` has the wrong width or a code out of range.
        """
        levels, size = self.config.levels, self.config.codebook_size
        codes = codes.cpu().long()
        if codes.dim() != 2 or codes.shape[1] != levels:
            raise ValueError(
                f"codes have shape {tuple(codes.shape)}, expected (n_items, {levels})"
            )
        if codes.numel() and not 0 <= int(codes.min()) <= int(codes.max()) < size:
            raise ValueError(f"codes outside [0, {size})")
        extra = collision_codes(codes)
        self.codes = torch.cat([codes, extra.unsqueeze(1)], dim=1)
        self.sizes = (size,) * levels + (int(extra.max()) + 1,)
        self._items = {tuple(row): j for j, row in enumerate(self.codes.tolist())}
        self.children = prefix_tree(self.codes, self.sizes)
        groups = Counter(map(tuple, codes.tolist()))
        self.stats = {
            "colliding_items": sum(n for n in groups.values() if n > 1),
            "largest_group": self.sizes[-1],
            "codes_used": [len(set(codes[:, i].tolist())) for i in range(levels)],
        }
        logger.info("semantic ids: %s", self.stats)

    @abstractmethod
    def quantize(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Turn each item vector into `levels` codes, coarse to fine.

        `fit` calls it inside `seeded(config.seed)`.

        Args:
            embeddings: `(n_items, dim)` float tensor.

        Returns:
            `(n_items, levels)` integer tensor with codes in
            `[0, codebook_size)`.
        """

    def encode(self, items: Sequence[int]) -> list[tuple[int, ...]]:
        """Return each item's Semantic ID: `levels` codes plus the collision code.

        Raises:
            RuntimeError: If `fit` has not been called.
        """
        if self.codes is None:
            raise RuntimeError("call fit() before encode()")
        return [tuple(row) for row in self.codes[list(items)].tolist()]

    def decode(self, semantic_id: Sequence[int]) -> int | None:
        """Return the item with this Semantic ID, or `None` if no item has it.

        TIGER can write IDs that belong to no item; the paper reports about
        0.1-1.6% of the top 10 across its datasets (Section 4.5). The beam
        search here walks the prefix tree, so it never writes one.
        """
        return self._items.get(tuple(semantic_id))


def collision_codes(codes: torch.Tensor) -> torch.Tensor:
    """Number the items that share the same codes 0, 1, 2, ... in item order.

    Args:
        codes: `(n_items, levels)` integer tensor.

    Returns:
        `(n_items,)` long tensor; 0 for every item whose codes are its own.
    """
    seen: Counter[tuple[int, ...]] = Counter()
    out = []
    for row in map(tuple, codes.tolist()):
        out.append(seen[row])
        seen[row] += 1
    return torch.tensor(out, dtype=torch.long)


def prefix_tree(codes: torch.Tensor, sizes: Sequence[int]) -> list[torch.Tensor]:
    """The Semantic IDs as a tree of tables, for decoding inside the tree.

    Table `l` has one row per distinct prefix of length `l` (table 0 has one
    row, the empty prefix) and one column per possible code at position `l`.
    An entry is the row of the longer prefix in table `l + 1`, or, in the last
    table, the item id; -1 where no item has that prefix.

    Args:
        codes: `(n_items, positions)` long tensor of distinct, complete IDs.
        sizes: Number of possible values at each position.

    Returns:
        One `(n_prefixes, sizes[l])` long tensor per position `l`.

    Raises:
        ValueError: If a code is not below its position's size, or two items
            have the same ID.
    """
    ids = [tuple(row) for row in codes.tolist()]
    if len(set(ids)) != len(ids):
        raise ValueError("two items have the same Semantic ID")
    depth = len(sizes)
    rows: list[dict[tuple[int, ...], int]] = [{} for _ in range(depth)]
    for row in ids:
        for d in range(depth):
            rows[d].setdefault(row[:d], len(rows[d]))
    tables = [
        torch.full((len(rows[d]), sizes[d]), -1, dtype=torch.long) for d in range(depth)
    ]
    for item, row in enumerate(ids):
        for d in range(depth):
            if not 0 <= row[d] < sizes[d]:
                raise ValueError(
                    f"code {row[d]} at position {d} is not below {sizes[d]}"
                )
            child = item if d == depth - 1 else rows[d + 1][row[: d + 1]]
            tables[d][rows[d][row[:d]], row[d]] = child
    return tables


def kmeans(
    points: torch.Tensor, k: int, *, iterations: int = 50
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd's k-means, started from `k` distinct random points.

    A cluster left without points restarts at the point furthest from its
    centre, so all `k` codes stay in use.

    Args:
        points: `(n, dim)` float tensor with `n >= k`.
        k: Number of clusters.
        iterations: Rounds of assignment and update.

    Returns:
        The `(k, dim)` centres and the `(n,)` cluster of each point.

    Raises:
        ValueError: If there are fewer points than clusters.
    """
    if len(points) < k:
        raise ValueError(f"k-means needs at least k={k} points, got {len(points)}")
    start = torch.randperm(len(points))[:k].to(points.device)
    centres = points[start].clone()
    assign = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for _ in range(iterations):
        distances = torch.cdist(points, centres)
        assign = distances.argmin(dim=1)
        for empty in (
            (torch.bincount(assign, minlength=k) == 0).nonzero().flatten().tolist()
        ):
            far = int(distances.gather(1, assign[:, None]).argmax())
            assign[far] = empty
            distances[far] = 0
        counts = torch.bincount(assign, minlength=k).clamp(min=1)
        centres = (
            torch.zeros_like(centres).index_add_(0, assign, points) / counts[:, None]
        )
    return centres, assign


class ResidualKMeansTokenizer(SemanticIdTokenizer):
    """Residual k-means: cluster the vectors, then cluster what each cluster missed.

    Level 1 runs k-means on the item vectors; level 2 runs it on each vector
    minus its level-1 centre, and so on. Cheaper than the paper's RQ-VAE,
    which trains a network around the same idea.
    """

    def quantize(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Residual k-means with `codebook_size` clusters per level."""
        residual = embeddings
        codes = []
        for _ in range(self.config.levels):
            centres, assign = kmeans(residual, self.config.codebook_size)
            codes.append(assign)
            residual = residual - centres[assign]
        return torch.stack(codes, dim=1)


class RQVAE(nn.Module):
    """The paper's RQ-VAE network: MLP encoder, residual quantizer, MLP decoder.

    The encoder shrinks each vector to `latent` numbers through the `hidden`
    widths with ReLU between layers; each level picks the codebook vector
    nearest to what is left of the latent and subtracts it; the decoder, the
    encoder's mirror image, rebuilds the input from the sum of the picks.
    """

    def __init__(self, dim: int, config: RQVAEConfig) -> None:
        super().__init__()
        widths = (dim, *config.hidden, config.latent)
        self.encoder = _mlp(widths)
        self.decoder = _mlp(widths[::-1])
        self.codebooks = nn.ParameterList(
            nn.Parameter(torch.randn(config.codebook_size, config.latent) * 0.02)
            for _ in range(config.levels)
        )
        self.beta = config.beta

    @torch.no_grad()
    def init_codebooks(self, x: torch.Tensor) -> None:
        """Start each codebook at the k-means centres of its level's residuals.

        The paper runs k-means on the first batch to keep codes from going
        unused (Section 3.1); this uses all of `x`.
        """
        residual = self.encoder(x)
        for codebook in self.codebooks:
            centres, assign = kmeans(residual, len(codebook))
            codebook.copy_(centres)
            residual = residual - centres[assign]

    def quantize(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Residual quantization of the latents `z`.

        Returns:
            The `(n, levels)` codes, the quantized latents (sum of the picked
            vectors), the codebook plus commitment loss of every level, and
            the residual each level quantized (detached).
        """
        residual, quantized = z, torch.zeros_like(z)
        codes, residuals, loss = [], [], z.new_zeros(())
        for codebook in self.codebooks:
            code = torch.cdist(residual, codebook).argmin(dim=1)
            picked = codebook[code]
            # The codebook loss moves codes towards residuals; the commitment
            # loss (weight beta) keeps the encoder close to its codes.
            loss = loss + _squared(picked, residual.detach())
            loss = loss + self.beta * _squared(residual, picked.detach())
            residuals.append(residual.detach())
            quantized = quantized + picked
            residual = residual - picked
            codes.append(code)
        return torch.stack(codes, dim=1), quantized, loss, residuals

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Losses of a batch: reconstruction, quantization; codes and residuals."""
        z = self.encoder(x)
        codes, quantized, rq_loss, residuals = self.quantize(z)
        # Straight-through: the decoder reads the codes, the gradient reaches z.
        rebuilt = self.decoder(z + (quantized - z).detach())
        return _squared(rebuilt, x), rq_loss, codes, residuals


def _squared(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared distance of each row pair, averaged over rows (the paper's norms)."""
    return ((a - b) ** 2).sum(dim=-1).mean()


def _mlp(widths: Sequence[int]) -> nn.Sequential:
    """Linear layers between consecutive widths, ReLU between them."""
    layers: list[nn.Module] = []
    for a, b in zip(widths, widths[1:], strict=False):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class RQVAETokenizer(SemanticIdTokenizer):
    """The paper's RQ-VAE: residual quantization inside a trained autoencoder.

    The encoder shrinks each 768-wide vector to 32 numbers, residual
    quantization picks one code per level, and a decoder must rebuild the
    vector from the codes (Section 3.1). The codebooks start from k-means,
    as in the paper.

    Trained as the paper describes, the network puts all 12,101 items on one
    code: Sentence-T5 vectors have length 1 and vary little (their summed
    variance is 0.16), so rebuilding every item as the average vector is
    almost as good as rebuilding it from its codes. Three changes keep the
    codes apart; `RQVAEConfig` lists them.

    Attributes:
        config: The layer widths and training settings.
        net: The `RQVAE` network, built by `fit`.
        losses: Mean losses at 20 evenly spaced epochs.
        device: Where the network trains.
    """

    config: RQVAEConfig

    def __init__(
        self, config: RQVAEConfig | None = None, device: str | None = None
    ) -> None:
        super().__init__(config or RQVAEConfig())
        # The network is small; on Apple silicon the CPU trains it faster than MPS.
        self.device = torch.device(device or "cpu")
        self.net: RQVAE | None = None
        self.losses: list[dict[str, float]] = []

    def quantize(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Train the RQ-VAE on the standardized item vectors and return their codes."""
        cfg = self.config
        x = embeddings.to(self.device)
        x = (x - x.mean(dim=0)) / x.std(dim=0).clamp(min=1e-8)
        self.net = net = RQVAE(x.shape[1], cfg).to(self.device)
        net.init_codebooks(x)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
        log_every = max(1, cfg.epochs // 20)
        for epoch in range(1, cfg.epochs + 1):
            sums = torch.zeros(2, device=self.device)
            used = torch.zeros(cfg.levels, cfg.codebook_size, dtype=torch.bool)
            batches = torch.randperm(len(x)).split(cfg.batch_size)
            for rows in batches:
                rebuilt, rq, codes, residuals = net(x[rows.to(self.device)])
                optimizer.zero_grad()
                (rebuilt + rq).backward()
                optimizer.step()
                sums += torch.stack([rebuilt.detach(), rq.detach()])
                for level in range(cfg.levels):
                    used[level, codes[:, level].cpu()] = True
            if epoch <= cfg.restart_epochs:
                _restart_unused(net, used, residuals)
            if epoch % log_every == 0:
                rebuilt_mean, rq_mean = (sums / len(batches)).tolist()
                self.losses.append(
                    {
                        "epoch": epoch,
                        "reconstruction": rebuilt_mean,
                        "quantization": rq_mean,
                    }
                )
                logger.info(
                    "rq-vae epoch %d reconstruction %.2f quantization %.2f",
                    epoch,
                    rebuilt_mean,
                    rq_mean,
                )
        net.eval()
        with torch.no_grad():
            codes, *_ = net.quantize(net.encoder(x))
        return codes


@torch.no_grad()
def _restart_unused(
    net: RQVAE, used: torch.Tensor, residuals: list[torch.Tensor]
) -> None:
    """Move each code no item picked this epoch onto a random residual of its level.

    Args:
        net: The network whose codebooks change.
        used: `(levels, codebook_size)`, True for codes picked this epoch.
        residuals: Per level, the residuals of the epoch's last batch.
    """
    for level, codebook in enumerate(net.codebooks):
        unused = (~used[level]).nonzero().flatten()
        if len(unused):
            pick = torch.randint(len(residuals[level]), (len(unused),))
            codebook[unused.to(codebook.device)] = residuals[level][
                pick.to(codebook.device)
            ]
