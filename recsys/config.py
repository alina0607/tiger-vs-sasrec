"""Configuration objects for the recommenders.

Every configuration is a frozen dataclass: once built it cannot be changed, so
the values recorded for a run are the values the model actually used.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Fields shared by every model configuration.

    Each model declares its own subclass and names it in `config_cls`.

    Attributes:
        seed: Seed for every random number generator in a run.
    """

    seed: int = 67


@dataclass(frozen=True)
class PopularityConfig(ModelConfig):
    """Configuration of `PopularityRecommender`; it has nothing to tune."""


@dataclass(frozen=True)
class SASRecConfig(ModelConfig):
    """Configuration of `SASRec`; defaults are the paper's settings for Beauty.

    Attributes:
        hidden: Width `d` of the embeddings and every layer.
        blocks: Number of self-attention blocks.
        heads: Attention heads per block.
        max_len: Longest history the model reads; older items are dropped.
        dropout: Dropout rate (the paper uses 0.5 on the sparse Amazon data).
        lr: Adam learning rate.
        batch_size: Users per training step.
        max_epochs: Upper bound on training epochs.
        eval_every: Epochs between two validation scores.
        patience: Validation checks without improvement before stopping.
    """

    hidden: int = 50
    blocks: int = 2
    heads: int = 1
    max_len: int = 50
    dropout: float = 0.5
    lr: float = 0.001
    batch_size: int = 128
    max_epochs: int = 200
    eval_every: int = 5
    patience: int = 10


@dataclass(frozen=True)
class TIGERConfig(ModelConfig):
    """Configuration of `TIGER`; the network's sizes are the paper's (p6).

    The paper also hashes each user into one of 2,000 extra tokens. That is
    left out here: `Recommender.recommend` receives histories, not users, so
    SASRec and TIGER see exactly the same input. The paper trains 200,000
    steps; at about 0.8 s a step on an Apple M5 that is over 40 hours, so
    training stops at `steps` = 40,000 (about 9 hours) or earlier, when
    validation NDCG@10 has not improved for `patience` checks, as SASRec does.

    Attributes:
        encoder_layers: Transformer layers that read the history.
        decoder_layers: Transformer layers that write the next Semantic ID.
        heads: Attention heads per layer.
        head_dim: Width of each head; 6 x 64 = 384 is wider than `d_model`,
            as T5 allows.
        d_model: Width of the token embeddings.
        d_ff: Width of the feed-forward layer.
        dropout: Dropout rate.
        max_history: Most recent items the encoder reads.
        steps: Most training steps.
        batch_size: Sequences per training step.
        lr: Learning rate for the first `warmup_steps`, then inverse
            square-root decay.
        warmup_steps: Steps at the constant learning rate.
        beam_size: Beams kept while writing an ID.
        eval_every: Training steps between two validation scores.
        patience: Validation checks without improvement before stopping.
    """

    encoder_layers: int = 4
    decoder_layers: int = 4
    heads: int = 6
    head_dim: int = 64
    d_model: int = 128
    d_ff: int = 1024
    dropout: float = 0.1
    max_history: int = 20
    steps: int = 40_000
    batch_size: int = 256
    lr: float = 0.01
    warmup_steps: int = 10_000
    beam_size: int = 20
    eval_every: int = 2_000
    patience: int = 3


@dataclass(frozen=True)
class SemanticIdConfig:
    """How long a Semantic ID is: the paper's main setting is 3 levels of 256 codes.

    Not a `ModelConfig`: a tokenizer is part of TIGER, not a model of its own.

    Attributes:
        levels: Codes computed from the item's vector, coarse to fine.
        codebook_size: Possible values of each code.
        seed: Seed for the clustering.
    """

    levels: int = 3
    codebook_size: int = 256
    seed: int = 67


@dataclass(frozen=True)
class RQVAEConfig(SemanticIdConfig):
    """RQ-VAE settings: the paper's network, with training changed to keep codes apart.

    The layer widths, latent size, `beta` and batch size are the paper's.
    Trained as the paper says (Adagrad, learning rate 0.4, 20,000 epochs) on
    the Sentence-T5 vectors, every item ends up on the same code. Three
    changes fix that: the vectors are standardized per dimension before
    training, the optimizer is AdamW at 0.001, and for the first
    `restart_epochs` epochs a code no item picked moves onto a random
    residual. 1,000 epochs are enough once codes stay apart.

    Attributes:
        hidden: Encoder layer widths from the 768-wide input down.
        latent: Width of the vector that is quantized.
        beta: Weight of the commitment loss.
        epochs: Training epochs.
        lr: AdamW learning rate.
        batch_size: Items per training step.
        restart_epochs: Epochs during which unused codes are restarted.
    """

    hidden: tuple[int, ...] = (512, 256, 128)
    latent: int = 32
    beta: float = 0.25
    epochs: int = 1_000
    lr: float = 0.001
    batch_size: int = 1024
    restart_epochs: int = 900
