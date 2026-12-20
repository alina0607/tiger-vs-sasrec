"""TIGER (Rajput et al., NeurIPS 2023): generative retrieval with Semantic IDs.

`TIGER` *is a* `GenerativeRecommender` and *has a* `SemanticIdTokenizer` and a
`TIGERNet`, the way `SASRec` has a `SASRecNet`. Every item becomes its
Semantic ID (`levels` codes plus a collision code); the encoder reads the IDs
of the last `max_history` items and the decoder writes the next item's ID one
code at a time. Beam search only follows prefixes that some item has
(`SemanticIdTokenizer.children`), so every ID it writes is an item.

Tokens: 0 is padding and the decoder's start token; code `c` at position `l`
of an ID is token `1 + sum(sizes[:l]) + c`, so a code means something
different at each position.
"""

import copy
import logging
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from recsys.base import GenerativeRecommender, History
from recsys.config import TIGERConfig
from recsys.data import Split
from recsys.decorators import seeded, timed
from recsys.embed import item_vectors
from recsys.evaluate import evaluate
from recsys.semantic_ids import RQVAETokenizer, SemanticIdTokenizer

logger = logging.getLogger(__name__)

PAD = 0


class Attention(nn.Module):
    """Multi-head attention whose heads together may be wider than the tokens (T5).

    `nn.MultiheadAttention` makes the heads exactly as wide as the tokens;
    the paper's 6 heads of 64 on 128-wide tokens need their own projections.
    """

    def __init__(self, d_model: int, heads: int, head_dim: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, head_dim, dropout
        self.q = nn.Linear(d_model, heads * head_dim, bias=False)
        self.kv = nn.Linear(d_model, 2 * heads * head_dim, bias=False)
        self.out = nn.Linear(heads * head_dim, d_model, bias=False)

    def forward(
        self, x: torch.Tensor, memory: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Attend from `x` (batch, n, d) to `memory` (batch, m, d).

        Args:
            x: The queries.
            memory: The keys and values.
            mask: Boolean, broadcastable to (batch, 1, n, m); True may be seen.
        """
        batch, n, _ = x.shape
        q = self.q(x).view(batch, n, self.heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv(memory)
            .view(batch, -1, 2, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        result: torch.Tensor = self.out(out.transpose(1, 2).reshape(batch, n, -1))
        return result


class Block(nn.Module):
    """A pre-norm transformer layer: self-attention, cross-attention (decoder), MLP."""

    def __init__(self, config: TIGERConfig, *, cross: bool) -> None:
        super().__init__()
        d, c = config.d_model, config
        self.self_norm = nn.RMSNorm(d)
        self.self_attn = Attention(d, c.heads, c.head_dim, c.dropout)
        self.cross_norm = nn.RMSNorm(d) if cross else None
        self.cross_attn = (
            Attention(d, c.heads, c.head_dim, c.dropout) if cross else None
        )
        self.ff_norm = nn.RMSNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, c.d_ff, bias=False),
            nn.ReLU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.d_ff, d, bias=False),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(
        self,
        x: torch.Tensor,
        self_mask: torch.Tensor,
        memory: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One layer; `memory` and its mask are used only by a decoder layer."""
        h = self.self_norm(x)
        x = x + self.drop(self.self_attn(h, h, self_mask))
        if self.cross_attn is not None and self.cross_norm is not None:
            if memory is None or memory_mask is None:
                raise ValueError("a decoder layer needs the encoder's memory")
            h = self.cross_norm(x)
            x = x + self.drop(self.cross_attn(h, memory, memory_mask))
        out: torch.Tensor = x + self.drop(self.ff(self.ff_norm(x)))
        return out


class TIGERNet(nn.Module):
    """The encoder-decoder transformer (T5 style) of the paper.

    The encoder reads the Semantic IDs of the history in both directions; the
    decoder writes the next item's ID one code at a time, looking only at the
    codes it already wrote and back at the encoder. Positions are learned
    embeddings (T5's relative position buckets are left out); histories are
    left-padded, so the newest item always sits at the same positions.
    """

    def __init__(self, config: TIGERConfig, n_tokens: int, id_length: int) -> None:
        super().__init__()
        d = config.d_model
        # No padding_idx: token 0 is also the decoder's start token and must
        # learn; padding in the history is hidden by the attention mask.
        self.embed = nn.Embedding(n_tokens, d)
        self.enc_pos = nn.Embedding(config.max_history * id_length, d)
        self.dec_pos = nn.Embedding(id_length, d)
        self.encoder = nn.ModuleList(
            Block(config, cross=False) for _ in range(config.encoder_layers)
        )
        self.decoder = nn.ModuleList(
            Block(config, cross=True) for _ in range(config.decoder_layers)
        )
        self.enc_norm = nn.RMSNorm(d)
        self.dec_norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, n_tokens, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def encode(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the history tokens, left-padded with `PAD`: (batch, length).

        Returns:
            The encoder states (batch, length, d) and the key mask
            (batch, 1, 1, length), True for real tokens.
        """
        positions = torch.arange(history.shape[1], device=history.device)
        x = self.drop(self.embed(history) + self.enc_pos(positions))
        mask = (history != PAD)[:, None, None, :]
        for block in self.encoder:
            x = block(x, mask)
        memory: torch.Tensor = self.enc_norm(x)
        return memory, mask

    def decode(
        self, memory: torch.Tensor, memory_mask: torch.Tensor, codes: torch.Tensor
    ) -> torch.Tensor:
        """Scores of every token at each decoder position.

        Args:
            memory: Encoder states, (batch, length, d).
            memory_mask: The mask `encode` returned.
            codes: Decoder input (batch, n): the start token, then the code
                tokens written so far.

        Returns:
            (batch, n, n_tokens) logits; position `i` predicts code `i`.
        """
        n = codes.shape[1]
        positions = torch.arange(n, device=codes.device)
        x = self.drop(self.embed(codes) + self.dec_pos(positions))
        causal = torch.ones(n, n, dtype=torch.bool, device=codes.device).tril()
        for block in self.decoder:
            x = block(x, causal, memory, memory_mask)
        logits: torch.Tensor = self.head(self.dec_norm(x))
        return logits

    def forward(self, history: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Logits of the next code at each decoder position (teacher forcing)."""
        memory, mask = self.encode(history)
        return self.decode(memory, mask, codes)


class TIGER(GenerativeRecommender):
    """TIGER: reads the history as Semantic IDs and writes the next item's ID.

    `fit` gives every item its Semantic ID (fitting the tokenizer unless it
    already is), then trains the network with cross-entropy on every next
    item of the training sequences. Training stops early when validation
    NDCG@10 has not improved for `patience` checks; the best weights are kept.

    With a `checkpoint` path, `fit` saves everything it needs to go on after
    each validation check: the Semantic IDs, the network, the optimizer and
    schedule, the step, the best weights so far and the random number state.
    A later `fit` with the same configuration resumes from that file, so an
    interrupted run loses at most `eval_every` steps; once training has
    finished, `fit` only loads the best weights.

    Attributes:
        tokenizer: Turns items into Semantic IDs and back.
        net: The encoder-decoder, built by `fit`.
        history: One entry per validation check: step, mean loss, NDCG@10.
        checkpoint: Where training is saved and resumed from; `None` saves nothing.
    """

    name = "tiger"
    config_cls = TIGERConfig
    config: TIGERConfig

    def __init__(
        self,
        config: TIGERConfig | None = None,
        tokenizer: SemanticIdTokenizer | None = None,
        *,
        vectors: Callable[[Split], torch.Tensor] = item_vectors,
        device: str | None = None,
        checkpoint: Path | None = None,
    ) -> None:
        """Build an untrained model.

        Args:
            config: Network and training settings.
            tokenizer: Turns items into Semantic IDs; the RQ-VAE by default.
            vectors: Gives the item vectors the tokenizer is fitted on.
            device: Where the network runs; MPS when available, else CPU.
            checkpoint: File to save training to and resume it from.
        """
        self.config = config or TIGERConfig()
        self.tokenizer = tokenizer or RQVAETokenizer()
        self.vectors = vectors
        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.checkpoint = checkpoint
        self.net: TIGERNet | None = None
        self.history: list[dict[str, float]] = []
        self._item_tokens = torch.empty(0, dtype=torch.long)
        self._tree: list[torch.Tensor] = []
        self._offsets: list[int] = []

    @timed
    def fit(self, split: Split) -> None:
        """Give items their Semantic IDs, then train; keep the best validation step.

        Raises:
            ValueError: If the checkpoint was written with another
                configuration or other Semantic IDs.
        """
        saved = self._load_checkpoint()
        if saved is not None:
            codes = saved["codes"]
            if self.tokenizer.codes is not None and not torch.equal(
                self.tokenizer.codes[:, :-1], codes
            ):
                raise ValueError(f"{self.checkpoint} holds other Semantic IDs")
            self.tokenizer.set_codes(codes)
        elif not self.tokenizer.fitted:
            self.tokenizer.fit(self.vectors(split))
        with seeded(self.config.seed):
            self._train(split, saved)

    def _load_checkpoint(self) -> dict[str, Any] | None:
        """The saved training state, or `None` when there is nothing to resume."""
        if self.checkpoint is None or not self.checkpoint.exists():
            return None
        saved: dict[str, Any] = torch.load(
            self.checkpoint, map_location=self.device, weights_only=True
        )
        if saved["config"] != asdict(self.config):
            raise ValueError(
                f"{self.checkpoint} was written with another configuration; "
                "delete it to start over"
            )
        logger.info("resuming from %s at step %d", self.checkpoint, saved["step"])
        return saved

    def _save_checkpoint(self, state: dict[str, Any]) -> None:
        """Write `state` to a temporary file, then rename it over the checkpoint.

        A run killed while writing leaves the previous checkpoint intact.
        """
        if self.checkpoint is None:
            return
        if self.tokenizer.codes is None:
            raise RuntimeError("the tokenizer is not fitted")
        state = {
            **state,
            "config": asdict(self.config),
            "codes": self.tokenizer.codes[:, :-1],
            "history": self.history,
            "rng_cpu": torch.get_rng_state(),
        }
        if self.device.type == "mps":
            state["rng_mps"] = torch.mps.get_rng_state()
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        part = self.checkpoint.with_name(self.checkpoint.name + ".part")
        torch.save(state, part)
        os.replace(part, self.checkpoint)

    def _prepare(self) -> None:
        """Token tables from the fitted tokenizer, on the model's device."""
        if self.tokenizer.codes is None:
            raise RuntimeError("the tokenizer is not fitted")
        sizes = self.tokenizer.sizes
        self._offsets = [1 + sum(sizes[:i]) for i in range(len(sizes))]
        tokens = self.tokenizer.codes + torch.tensor(self._offsets)
        # One extra all-padding row: item id `n_items` stands for "no item".
        padding = torch.full((1, len(sizes)), PAD, dtype=torch.long)
        self._item_tokens = torch.cat([tokens, padding]).to(self.device)
        self._tree = [t.to(self.device) for t in self.tokenizer.children]

    def _train(self, split: Split, saved: dict[str, Any] | None) -> None:
        cfg = self.config
        self._prepare()
        sizes = self.tokenizer.sizes
        self.net = net = TIGERNet(cfg, 1 + sum(sizes), len(sizes)).to(self.device)
        optimizer = torch.optim.Adafactor(net.parameters(), lr=cfg.lr)
        # Constant during the warm-up, then inverse square root (the paper's).
        warmup = cfg.warmup_steps
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: math.sqrt(warmup / max(step, warmup))
        )
        best, best_state, waited, step = -1.0, copy.deepcopy(net.state_dict()), 0, 0
        if saved is not None:
            best_state, best = saved["best_net"], saved["best"]
            waited, step = saved["waited"], saved["step"]
            self.history = list(saved["history"])
            if saved["done"]:
                net.load_state_dict(best_state)
                return
            net.load_state_dict(saved["net"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            torch.set_rng_state(saved["rng_cpu"].cpu())
            if "rng_mps" in saved and self.device.type == "mps":
                torch.mps.set_rng_state(saved["rng_mps"].cpu())
        histories, targets = self._training_pairs(split)
        per_epoch = math.ceil(len(targets) / cfg.batch_size)
        losses: list[torch.Tensor] = []
        done = False
        while not done:
            # The order of each epoch depends only on the seed and the epoch,
            # so a resumed run reads the same batches as an uninterrupted one.
            epoch, offset = divmod(step, per_epoch)
            order = torch.randperm(
                len(targets), generator=torch.Generator().manual_seed(cfg.seed + epoch)
            )
            for rows in order.split(cfg.batch_size)[offset:]:
                net.train()
                history = self._tokens(histories[rows].to(self.device))
                target = self._item_tokens[targets[rows].to(self.device)]
                start = torch.full_like(target[:, :1], PAD)
                logits = net(history, torch.cat([start, target[:, :-1]], dim=1))
                loss = nn.functional.cross_entropy(
                    logits.flatten(0, 1), target.flatten()
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                schedule.step()
                losses.append(loss.detach())
                step += 1
                if step % cfg.eval_every and step < cfg.steps:
                    continue
                ndcg = evaluate(self, split, part="valid", ks=(10,))["ndcg@10"]
                mean_loss = float(torch.stack(losses).mean())
                losses = []
                self.history.append({"step": step, "loss": mean_loss, "ndcg@10": ndcg})
                logger.info(
                    "step %d loss %.4f valid ndcg@10 %.4f", step, mean_loss, ndcg
                )
                if ndcg > best:
                    best, best_state, waited = ndcg, copy.deepcopy(net.state_dict()), 0
                else:
                    waited += 1
                done = step >= cfg.steps or waited >= cfg.patience
                self._save_checkpoint(
                    {
                        "step": step,
                        "best": best,
                        "waited": waited,
                        "done": done,
                        "net": net.state_dict(),
                        "best_net": best_state,
                        "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(),
                    }
                )
                if done:
                    break
        net.load_state_dict(best_state)

    def _training_pairs(self, split: Split) -> tuple[torch.Tensor, torch.Tensor]:
        """Each next item of the training sequences, after up to `max_history` items.

        Returns:
            Histories as item ids, left-padded with `n_items`:
            (pairs, max_history); and the next item of each: (pairs,).
        """
        length, pad = self.config.max_history, split.n_items
        rows, targets = [], []
        for seq in split.train():
            for i in range(1, len(seq)):
                before = list(seq[max(0, i - length) : i])
                rows.append([pad] * (length - len(before)) + before)
                targets.append(seq[i])
        return torch.tensor(rows), torch.tensor(targets)

    def _tokens(self, items: torch.Tensor) -> torch.Tensor:
        """(batch, max_history) item ids -> (batch, max_history * id_length) tokens."""
        return self._item_tokens[items].flatten(1)

    def _history_items(self, histories: Sequence[History]) -> torch.Tensor:
        """The last `max_history` items of each history, left-padded, on the device."""
        length, pad = self.config.max_history, len(self._item_tokens) - 1
        rows = []
        for history in histories:
            last = list(history)[-length:]
            rows.append([pad] * (length - len(last)) + last)
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def generate(
        self, histories: Sequence[History], k: int, *, chunk: int = 128
    ) -> list[list[tuple[int, ...]]]:
        """Beam search inside the prefix tree for the `k` most likely unseen items.

        At the last code, items already in the history are removed, so all
        `k` results are new items. A history whose beams end in fewer than
        `k` new items is searched again with twice as many beams.

        Args:
            histories: One item-id sequence per user, oldest first.
            k: IDs to return per history.
            chunk: Histories searched at once (bounds memory).

        Raises:
            RuntimeError: If `fit` has not been called.
        """
        if self.net is None:
            raise RuntimeError("call fit() before generate()")
        out: list[list[tuple[int, ...]]] = []
        was_training = self.net.training
        self.net.eval()
        with torch.no_grad():
            for start in range(0, len(histories), chunk):
                part = histories[start : start + chunk]
                found = self._beam_search(part, k, max(self.config.beam_size, k))
                out.extend(self.tokenizer.encode(items) for items in found)
        self.net.train(was_training)
        return out

    def _beam_search(
        self, histories: Sequence[History], k: int, beams: int
    ) -> list[list[int]]:
        """Top `k` unseen items per history, retrying short ones with more beams."""
        if self.net is None:
            raise RuntimeError("call fit() before generate()")
        n_items = len(self._item_tokens) - 1
        if k > n_items:
            raise ValueError(f"k={k} is more than the {n_items} items")
        batch = len(histories)
        memory, mask = self.net.encode(self._tokens(self._history_items(histories)))
        seen = torch.zeros(batch, n_items, dtype=torch.bool, device=self.device)
        for row, history in enumerate(histories):
            seen[row, list(history)] = True
        # Beam state: decoder input, row in the current tree table, log-probability.
        codes = torch.full((batch, 1, 1), PAD, dtype=torch.long, device=self.device)
        prefix = torch.zeros(batch, 1, dtype=torch.long, device=self.device)
        score = torch.zeros(batch, 1, device=self.device)
        last = len(self._tree) - 1
        for level, table in enumerate(self._tree):
            width, size, offset = codes.shape[1], table.shape[1], self._offsets[level]
            logits = self.net.decode(
                memory.repeat_interleave(width, 0),
                mask.repeat_interleave(width, 0),
                codes.flatten(0, 1),
            )[:, -1]
            logp = logits.log_softmax(-1)[:, offset : offset + size]
            child = table[prefix]  # (batch, width, size); -1 where no item has it
            valid = (child >= 0) & torch.isfinite(score)[..., None]
            if level == last:
                is_seen = seen.gather(1, child.clamp(min=0).flatten(1))
                valid &= ~is_seen.view_as(child)
            total = score[..., None] + logp.view(batch, width, size)
            cand = torch.where(valid, total, float("-inf")).flatten(1)
            score, index = cand.topk(min(k if level == last else beams, cand.shape[1]))
            beam = (index // size)[..., None].expand(-1, -1, codes.shape[2])
            token = (index % size + offset)[..., None]
            codes = torch.cat([codes.gather(1, beam), token], dim=2)
            prefix = child.flatten(1).gather(1, index)
        items: list[list[int]] = prefix.tolist()
        short = (torch.isfinite(score).sum(dim=1) < k).nonzero().flatten().tolist()
        if short:
            if beams >= n_items:
                raise ValueError(f"a history leaves fewer than k={k} unseen items")
            again = self._beam_search([histories[r] for r in short], k, beams * 2)
            for row, result in zip(short, again, strict=True):
                items[row] = result
        return items
