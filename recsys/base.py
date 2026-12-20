"""Abstract base classes for the recommenders.

The hierarchy branches where the TIGER paper separates two ways of retrieving
items. `ScoringRecommender` scores every item and returns the top k
(popularity, SASRec). `GenerativeRecommender` writes the Semantic ID of the
next item one code at a time (TIGER).

Item ids are column indices: column `j` of a score matrix is item `j`.
"""

from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import torch

from recsys.config import ModelConfig
from recsys.data import Split
from recsys.registry import RecommenderMeta
from recsys.semantic_ids import SemanticIdTokenizer

# One user's interaction history: item ids, oldest first.
History = Sequence[int]


class Recommender(metaclass=RecommenderMeta):
    """Base class of every model.

    A concrete subclass must set the class attributes `name` and
    `config_cls`, and set `self.config` in `__init__`; the metaclass
    checks all three.
    """

    name: ClassVar[str]
    config_cls: ClassVar[type[ModelConfig]]
    config: ModelConfig

    @abstractmethod
    def fit(self, split: Split) -> None:
        """Train on the training sequences of `split`.

        Args:
            split: The dataset split to train on.
        """

    @abstractmethod
    def recommend(self, histories: Sequence[History], k: int) -> list[list[int]]:
        """Return the top `k` item ids for each history, best first.

        Args:
            histories: One item-id sequence per user, oldest first.
            k: How many items to return per user.

        Returns:
            One list of `k` item ids per history.
        """


class ScoringRecommender(Recommender):
    """Recommender that scores every item and returns the highest-scoring ones.

    Subclasses implement `score_all`; ranking and the removal of items the
    user already has are shared here.
    """

    @abstractmethod
    def score_all(self, histories: Sequence[History]) -> torch.Tensor:
        """Score every item for every history.

        Returns:
            A `(len(histories), n_items)` tensor; higher is better.
        """

    def recommend(self, histories: Sequence[History], k: int) -> list[list[int]]:
        """Return the `k` highest-scoring items not already in each history.

        Raises:
            ValueError: If `score_all` returns the wrong shape, `k` is out of
                range, or a history leaves fewer than `k` unseen items.
        """
        with torch.no_grad():
            scores = self.score_all(histories)
            if scores.dim() != 2 or scores.shape[0] != len(histories):
                raise ValueError(
                    f"score_all returned shape {tuple(scores.shape)}; "
                    f"expected ({len(histories)}, n_items)"
                )
            n_items = scores.shape[1]
            if not 1 <= k <= n_items:
                raise ValueError(f"k must be between 1 and {n_items}, got {k}")
            # Work on a float copy: the masking below must not change a tensor
            # the model may still hold, and -inf needs a floating-point dtype.
            scores = scores.to(torch.float32, copy=True)
            rows = [row for row, history in enumerate(histories) for _ in history]
            cols = [item for history in histories for item in history]
            scores[rows, cols] = float("-inf")
            if len(histories) and int(torch.isfinite(scores).sum(dim=1).min()) < k:
                raise ValueError(f"a history leaves fewer than k={k} unseen items")
            return scores.topk(k, dim=1).indices.tolist()


class GenerativeRecommender(Recommender):
    """Recommender that writes the next item's Semantic ID instead of scoring items.

    Subclasses implement `generate`; turning the IDs back into items with
    the tokenizer and checking them is shared here, as ranking is shared in
    `ScoringRecommender`.

    Attributes:
        tokenizer: Turns items into Semantic IDs and back.
    """

    tokenizer: SemanticIdTokenizer

    @abstractmethod
    def generate(
        self, histories: Sequence[History], k: int
    ) -> list[list[tuple[int, ...]]]:
        """Write the `k` most likely next Semantic IDs for each history.

        Only IDs of items that are not in the history count, so the result
        can be compared with a `ScoringRecommender`, which removes them too.

        Returns:
            One list of `k` Semantic IDs per history, most likely first.
        """

    def recommend(self, histories: Sequence[History], k: int) -> list[list[int]]:
        """Return the items behind the `k` most likely Semantic IDs.

        Raises:
            ValueError: If `generate` returns a list of the wrong length, an
                ID that no item has (the paper's Section 4.5), an item already
                in the history, or the same item twice.
        """
        lists = self.generate(histories, k)
        if len(lists) != len(histories):
            raise ValueError(
                f"generate returned {len(lists)} lists for {len(histories)} histories"
            )
        out = []
        for ids, history in zip(lists, histories, strict=True):
            items = [self.tokenizer.decode(i) for i in ids]
            if len(items) != k:
                raise ValueError(f"generate returned {len(items)} IDs, expected {k}")
            if None in items:
                raise ValueError("generate returned an ID that no item has")
            found = [item for item in items if item is not None]
            if set(found) & set(history) or len(set(found)) != k:
                raise ValueError("generate returned a seen or repeated item")
            out.append(found)
        return out
