import dataclasses

import pytest
import torch
from torch import nn

from recsys.base import GenerativeRecommender, Recommender, ScoringRecommender
from recsys.config import ModelConfig, SemanticIdConfig, TIGERConfig
from recsys.data import Split
from recsys.evaluate import evaluate
from recsys.models.tiger import TIGER, Block, TIGERNet
from recsys.registry import RecommenderMeta
from recsys.runlog import RunLog
from recsys.semantic_ids import ResidualKMeansTokenizer, SemanticIdTokenizer

N_ITEMS = 20
SMALL = TIGERConfig(
    encoder_layers=1,
    decoder_layers=1,
    heads=2,
    head_dim=8,
    d_model=16,
    d_ff=32,
    dropout=0.0,
    max_history=4,
    steps=400,
    batch_size=16,
    lr=0.01,
    warmup_steps=50,
    beam_size=10,
    eval_every=100,
    patience=3,
)


def counting_split() -> Split:
    """Every user buys consecutive items, wrapping from 19 to 0 (as in test_sasrec)."""
    sequences = tuple(
        tuple((s + i) % N_ITEMS for i in range(6))
        for s in range(N_ITEMS)
        for _ in range(3)
    )
    return Split(
        sequences, tuple(f"u{i}" for i in range(len(sequences))), tuple("x" * N_ITEMS)
    )


def item_vectors(split: Split) -> torch.Tensor:
    return torch.randn(split.n_items, 8, generator=torch.Generator().manual_seed(0))


def tokenizer() -> ResidualKMeansTokenizer:
    # 4 x 4 codes for 20 items: some items must share codes.
    return ResidualKMeansTokenizer(SemanticIdConfig(levels=2, codebook_size=4))


def model() -> TIGER:
    return TIGER(SMALL, tokenizer(), vectors=item_vectors, device="cpu")


@pytest.fixture(scope="module")
def fitted() -> TIGER:
    m = model()
    m.fit(counting_split())
    return m


def test_the_two_branches_of_recommender():
    assert issubclass(GenerativeRecommender, Recommender)
    assert not issubclass(GenerativeRecommender, ScoringRecommender)
    assert issubclass(TIGER, GenerativeRecommender)
    assert GenerativeRecommender.__abstractmethods__ == {"fit", "generate"}


class FixedIds(GenerativeRecommender):
    """Serves fixed Semantic IDs, so the shared recommend is tested on its own."""

    name = "fixed-ids"
    config_cls = ModelConfig

    def __init__(self, ids):
        self.config = ModelConfig()
        self.tokenizer = ResidualKMeansTokenizer(
            SemanticIdConfig(levels=1, codebook_size=4)
        )
        self.tokenizer.fit(torch.eye(4))
        self.ids = ids

    def fit(self, split):
        pass

    def generate(self, histories, k):
        return [self.ids[:k] for _ in histories]


def ids_of(items):
    return FixedIds([]).tokenizer.encode(items)


def test_recommend_turns_ids_back_into_items():
    model = FixedIds(ids_of([2, 0, 3]))
    assert model.recommend([[1]], k=2) == [[2, 0]]


@pytest.mark.parametrize(
    ("ids", "history", "k", "message"),
    [
        (ids_of([2]), [], 2, "returned 1 IDs"),
        ([(3, 9)], [], 1, "no item has"),
        (ids_of([2, 1]), [1], 2, "seen or repeated"),
        (ids_of([2, 2]), [], 2, "seen or repeated"),
    ],
)
def test_recommend_rejects_bad_ids(ids, history, k, message):
    with pytest.raises(ValueError, match=message):
        FixedIds(ids).recommend([history], k=k)


def test_tiger_is_registered_and_logs_its_config():
    RecommenderMeta._registry["tiger"] = TIGER
    assert RecommenderMeta.get("tiger") is TIGER
    with RunLog() as log:
        model()
    assert log.models[0]["name"] == "tiger"
    assert log.models[0]["config"]["seed"] == 67


def test_tiger_config_has_the_papers_network():
    config = TIGERConfig()
    assert isinstance(config, ModelConfig)
    assert (config.encoder_layers, config.decoder_layers) == (4, 4)
    sizes = (config.heads, config.head_dim, config.d_model, config.d_ff)
    assert sizes == (6, 64, 128, 1024)
    assert (config.max_history, config.batch_size, config.lr) == (20, 256, 0.01)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.d_model = 64  # type: ignore[misc]


def test_attention_may_be_wider_than_the_tokens():
    net = TIGERNet(TIGERConfig(), n_tokens=10, id_length=4)
    block = net.encoder[0]
    assert isinstance(block, Block)
    assert block.self_attn.q.weight.shape == (6 * 64, 128)
    logits = net(torch.tensor([[0, 0, 1, 2, 3, 4]]), torch.tensor([[0, 5, 6]]))
    assert logits.shape == (1, 3, 10)


def test_a_decoder_position_never_sees_the_codes_after_it():
    net = TIGERNet(SMALL, n_tokens=10, id_length=4).eval()
    history = torch.tensor([[0, 0, 1, 2, 3, 4]])
    a = net(history, torch.tensor([[0, 5, 6, 7]]))
    b = net(history, torch.tensor([[0, 5, 6, 9]]))  # only the last code differs
    assert torch.allclose(a[0, :3], b[0, :3])
    assert not torch.allclose(a[0, 3], b[0, 3])


def test_padding_in_the_history_changes_nothing():
    net = TIGERNet(SMALL, n_tokens=10, id_length=2).eval()
    codes = torch.tensor([[0, 5]])
    history = torch.tensor([[0, 0, 1, 2]])
    before = net.decode(*net.encode(history), codes)
    # Whatever the padded positions hold, no real position attends to them.
    with torch.no_grad():
        net.enc_pos.weight[:2] = 100.0
    after = net.decode(*net.encode(history), codes)
    assert torch.allclose(before, after, atol=1e-5)


def test_fit_fits_the_tokenizer_from_the_item_vectors(fitted):
    assert fitted.tokenizer.fitted
    assert isinstance(fitted.net, TIGERNet)
    assert not isinstance(fitted, nn.Module)


def test_learns_that_the_next_item_follows_the_last_one(fitted):
    scores = evaluate(fitted, counting_split(), ks=(1, 10))
    # Every item is equally popular here, so guessing gets recall@1 near 1/20.
    assert scores["recall@1"] > 0.7
    assert scores["recall@10"] == 1.0


def test_generate_returns_k_unseen_items_best_first(fitted):
    history = list(range(15))
    ids = fitted.generate([history], k=5)[0]
    items = [fitted.tokenizer.decode(i) for i in ids]
    assert len(set(items)) == 5
    assert not set(items) & set(history)
    assert items[0] == 15


def test_a_short_beam_is_searched_again_with_more_beams(fitted):
    # 18 of 20 items seen: 2 beams almost never reach both new items at once.
    small = TIGER(
        dataclasses.replace(SMALL, beam_size=1), fitted.tokenizer, device="cpu"
    )
    small.net, small._item_tokens = fitted.net, fitted._item_tokens
    small._tree, small._offsets = fitted._tree, fitted._offsets
    history = list(range(18))
    assert sorted(small.recommend([history], k=2)[0]) == [18, 19]


def test_asking_for_more_items_than_are_unseen_is_an_error(fitted):
    with pytest.raises(ValueError, match="fewer than k=3"):
        fitted.recommend([list(range(18))], k=3)


def test_best_validation_checkpoint_is_kept(fitted):
    best = max(h["ndcg@10"] for h in fitted.history)
    valid = evaluate(fitted, counting_split(), part="valid", ks=(10,))["ndcg@10"]
    assert valid == pytest.approx(best)


def test_same_seed_trains_the_same_model():
    a, b = model(), model()
    a.fit(counting_split())
    b.fit(counting_split())
    assert a.generate([[1, 2, 3]], k=5) == b.generate([[1, 2, 3]], k=5)


def test_generate_before_fit_is_an_error():
    with pytest.raises(RuntimeError, match="call fit"):
        model().generate([[1]], k=1)


def test_a_fitted_tokenizer_is_not_fitted_again(monkeypatch):
    tok = tokenizer()
    tok.fit(item_vectors(counting_split()))
    codes = tok.codes

    def refit(embeddings):
        raise AssertionError("fit called again")

    monkeypatch.setattr(tok, "fit", refit)
    TIGER(dataclasses.replace(SMALL, steps=1), tok, device="cpu").fit(counting_split())
    assert tok.codes is codes


def test_tokenizer_is_a_semantic_id_tokenizer():
    assert isinstance(model().tokenizer, SemanticIdTokenizer)


class SimulatedCrashError(Exception):
    pass


def test_an_interrupted_run_resumes_to_the_same_model(tmp_path, monkeypatch):
    path = tmp_path / "tiger.pt"
    whole = model()
    whole.fit(counting_split())

    broken = TIGER(
        SMALL, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path
    )
    save = broken._save_checkpoint

    def save_then_stop(state):
        save(state)
        if state["step"] == 200:
            raise SimulatedCrashError

    monkeypatch.setattr(broken, "_save_checkpoint", save_then_stop)
    with pytest.raises(SimulatedCrashError):
        broken.fit(counting_split())
    assert torch.load(path, weights_only=True)["step"] == 200

    resumed = TIGER(
        SMALL, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path
    )
    resumed.fit(counting_split())
    assert resumed.history == whole.history
    histories = [[1, 2, 3], [7, 8], [15]]
    assert resumed.generate(histories, k=5) == whole.generate(histories, k=5)


def test_a_finished_checkpoint_is_loaded_without_training(tmp_path, monkeypatch):
    path = tmp_path / "tiger.pt"
    first = TIGER(
        SMALL, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path
    )
    first.fit(counting_split())
    assert torch.load(path, weights_only=True)["done"]

    again = TIGER(
        SMALL, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path
    )

    def no_training(split):
        raise AssertionError("trained again")

    def no_vectors(split):
        raise AssertionError("tokenizer fitted again")

    monkeypatch.setattr(again, "_training_pairs", no_training)
    again.vectors = no_vectors
    again.fit(counting_split())
    assert again.history == first.history
    assert again.generate([[1, 2, 3]], k=5) == first.generate([[1, 2, 3]], k=5)


def test_a_checkpoint_from_another_config_is_refused(tmp_path):
    path = tmp_path / "tiger.pt"
    short = dataclasses.replace(SMALL, steps=100)
    TIGER(short, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path).fit(
        counting_split()
    )
    other = TIGER(
        SMALL, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path
    )
    with pytest.raises(ValueError, match="another configuration"):
        other.fit(counting_split())


def test_a_checkpoint_with_other_semantic_ids_is_refused(tmp_path):
    path = tmp_path / "tiger.pt"
    short = dataclasses.replace(SMALL, steps=100)
    TIGER(short, tokenizer(), vectors=item_vectors, device="cpu", checkpoint=path).fit(
        counting_split()
    )
    tok = tokenizer()
    tok.fit(torch.randn(N_ITEMS, 8, generator=torch.Generator().manual_seed(1)))
    other = TIGER(short, tok, vectors=item_vectors, device="cpu", checkpoint=path)
    with pytest.raises(ValueError, match="other Semantic IDs"):
        other.fit(counting_split())
