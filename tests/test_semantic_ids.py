import dataclasses

import pytest
import torch

from recsys.config import RQVAEConfig, SemanticIdConfig
from recsys.semantic_ids import (
    RQVAE,
    ResidualKMeansTokenizer,
    RQVAETokenizer,
    SemanticIdTokenizer,
    collision_codes,
    kmeans,
    prefix_tree,
)

SMALL = SemanticIdConfig(levels=2, codebook_size=4)


def vectors(n=20, dim=8):
    return torch.randn(n, dim, generator=torch.Generator().manual_seed(0))


class Fixed(SemanticIdTokenizer):
    """Serves fixed codes, so the shared part of fit is tested on its own."""

    def __init__(self, codes, config=SMALL):
        super().__init__(config)
        self.fixed = torch.tensor(codes)

    def quantize(self, embeddings):
        return self.fixed


def test_a_tokenizer_writes_only_quantize():
    assert SemanticIdTokenizer.__abstractmethods__ == {"quantize"}
    with pytest.raises(TypeError, match="abstract"):
        SemanticIdTokenizer()  # type: ignore[abstract]


def test_collision_code_numbers_items_that_share_codes_in_item_order():
    codes = torch.tensor([[1, 2], [0, 0], [1, 2], [1, 2], [0, 1]])
    assert collision_codes(codes).tolist() == [0, 0, 1, 2, 0]


def test_fit_appends_the_collision_code_and_every_id_is_unique():
    tok = Fixed([[1, 2], [0, 0], [1, 2]])
    tok.fit(torch.zeros(3, 5))
    assert tok.encode([0, 1, 2]) == [(1, 2, 0), (0, 0, 0), (1, 2, 1)]
    assert tok.sizes == (4, 4, 2)
    assert tok.stats["colliding_items"] == 2
    assert tok.stats["codes_used"] == [2, 2]


def test_decode_inverts_encode_and_an_unknown_id_is_none():
    tok = Fixed([[1, 2], [0, 0], [1, 2]])
    tok.fit(torch.zeros(3, 5))
    assert [tok.decode(i) for i in tok.encode([2, 0, 1])] == [2, 0, 1]
    assert tok.decode((3, 3, 0)) is None
    assert tok.decode((1, 2)) is None  # a prefix is not an item


def test_encode_before_fit_is_an_error():
    with pytest.raises(RuntimeError, match="call fit"):
        Fixed([[0, 0]]).encode([0])


@pytest.mark.parametrize(
    ("codes", "message"),
    [([[0, 0, 0]], "shape"), ([[0, 4]], "outside"), ([[-1, 0]], "outside")],
)
def test_bad_codes_from_quantize_are_rejected(codes, message):
    with pytest.raises(ValueError, match=message):
        Fixed(codes).fit(torch.zeros(1, 5))


def test_prefix_tree_leads_from_the_root_to_each_item():
    codes = torch.tensor([[1, 2, 0], [0, 0, 0], [1, 2, 1], [1, 3, 0]])
    tree = prefix_tree(codes, (4, 4, 2))
    for item, row in enumerate(codes.tolist()):
        node = 0
        for depth, code in enumerate(row):
            node = int(tree[depth][node, code])
            assert node >= 0
        assert node == item
    # From the root only codes 0 and 1 lead anywhere; under (1,) only 2 and 3.
    assert (tree[0][0] >= 0).tolist() == [True, True, False, False]
    assert (tree[1][int(tree[0][0, 1])] >= 0).tolist() == [False, False, True, True]


def test_prefix_tree_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="same Semantic ID"):
        prefix_tree(torch.tensor([[1, 0], [1, 0]]), (2, 2))


def test_kmeans_uses_every_cluster():
    points = torch.cat([torch.zeros(10, 2), torch.ones(10, 2)])  # only 2 distinct
    torch.manual_seed(0)
    centres, assign = kmeans(points, 3)
    assert centres.shape == (3, 2)
    assert set(assign.tolist()) == {0, 1, 2}


def test_kmeans_needs_enough_points():
    with pytest.raises(ValueError, match="at least k=5"):
        kmeans(torch.zeros(3, 2), 5)


def test_residual_kmeans_gives_unique_ids_and_is_seeded():
    a, b = ResidualKMeansTokenizer(SMALL), ResidualKMeansTokenizer(SMALL)
    a.fit(vectors())
    b.fit(vectors())
    assert a.codes is not None
    assert b.codes is not None
    assert torch.equal(a.codes, b.codes)
    assert len(set(a.encode(range(20)))) == 20
    assert a.stats["codes_used"] == [4, 4]


def test_rqvae_net_shrinks_to_the_latent_and_rebuilds_the_input():
    cfg = RQVAEConfig(levels=2, codebook_size=4, hidden=(6,), latent=3)
    net = RQVAE(8, cfg)
    x = vectors()
    assert net.encoder(x).shape == (20, 3)
    rebuilt, rq, codes, residuals = net(x)
    assert rebuilt.dim() == rq.dim() == 0
    assert codes.shape == (20, 2)
    assert len(residuals) == 2


def test_rqvae_tokenizer_trains_and_keeps_its_losses():
    cfg = RQVAEConfig(
        levels=2,
        codebook_size=4,
        hidden=(6,),
        latent=3,
        epochs=20,
        batch_size=8,
        restart_epochs=10,
    )
    tok = RQVAETokenizer(cfg, device="cpu")
    tok.fit(vectors())
    assert tok.codes is not None
    assert tok.codes.shape == (20, 3)
    assert len(tok.losses) == 20
    assert len(set(tok.encode(range(20)))) == 20
    assert isinstance(tok.net, RQVAE)


def test_rqvae_config_keeps_the_papers_network():
    rq = RQVAEConfig()
    assert isinstance(rq, SemanticIdConfig)
    assert (rq.levels, rq.codebook_size) == (3, 256)
    assert (rq.hidden, rq.latent, rq.beta, rq.batch_size) == (
        (512, 256, 128),
        32,
        0.25,
        1024,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        rq.latent = 8  # type: ignore[misc]


def test_set_codes_rebuilds_the_same_ids_without_fitting():
    fitted = ResidualKMeansTokenizer(SMALL)
    fitted.fit(vectors())
    assert fitted.codes is not None
    restored = ResidualKMeansTokenizer(SMALL)
    restored.set_codes(fitted.codes[:, :-1])
    assert restored.codes is not None
    assert torch.equal(restored.codes, fitted.codes)
    assert restored.encode(range(20)) == fitted.encode(range(20))
