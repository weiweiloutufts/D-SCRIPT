import pytest
import torch

from dscript.models.contact_torch import ContactCNN
from dscript.models.embedding import FullyConnectedEmbed
from dscript.models.interaction_interface import (
    InteractionInputs,
    ModelInteraction,
)


def _model(**kwargs):
    config = dict(
        interface_d_model=32,
        num_interface_tokens=3,
        num_negative_interface_tokens=5,
        interface_transformer_layers=1,
        interface_transformer_heads=4,
        interface_transformer_dropout=0.0,
        interface_hard_topk=3,
        interface_attention_temperature=0.5,
    )
    config.update(kwargs)
    return ModelInteraction(
        FullyConnectedEmbed(8, 8, 0.0),
        ContactCNN(8, width=3, out_channels=8, attn_pool_size=4, attn_dropout=0.0),
        False,
        0.0,
        grid_size=4,
        classifier_d_model=8,
        contact_max_length=8,
        map_out_channels=8,
        **config,
    )


def test_interface_latents_feed_transformer_and_receive_gradients():
    model = _model()
    assert torch.count_nonzero(model.clf.logit_head.weight) > 0
    assert model.clf.logit_head.weight.std() > 0.01
    seen = {}

    def capture(_module, args):
        seen["shape"] = tuple(args[0].shape)

    handle = model.clf.transformer.register_forward_pre_hook(capture)
    try:
        _, logit, feat = model.map_predict(
            InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
        )
        logit.sum().backward()
    finally:
        handle.remove()

    assert seen["shape"] == (1, 22, 32)
    assert feat.shape == (1, 32)
    assert len(model.clf.transformer.layers) == 1
    assert model.clf.transformer.layers[0].linear1.out_features == 64
    assert isinstance(model.clf.transformer.norm, torch.nn.LayerNorm)
    # The main prediction path uses only the negative interface bank.
    assert model.clf.interface_query.grad is None
    assert model.clf.negative_interface_query.grad is not None
    assert model.clf.sequence_proj[0].weight.grad is not None
    assert model.clf.interface_fusion[0].weight.grad is not None
    assert model.clf.original_feature_proj[0].weight.grad is not None
    assert model.clf.feature_extractor.map_stage1[0].weight.grad is not None
    assert model.clf.map_token_proj[0].weight.grad is not None
    assert model.clf.map_position.grad is not None
    assert model.clf.map_pool.weight.grad is not None
    assert model.clf.feature_extractor.use_map_stage2 is False
    assert model.clf.feature_extractor.map_stage2[0].weight.grad is None
    assert model.clf.interface_pool.weight.grad is not None
    assert model.clf.transformer.layers[0].self_attn.in_proj_weight.grad is not None
    assert model.clf.interaction_head[0].weight.grad is not None
    assert model.clf.interaction_residual[0].weight.grad is not None
    assert model.clf.logit_head.weight.grad is not None
    pool_weights = model.clf.last_interface_pool_weights
    negative_pool_weights = model.clf.last_negative_interface_pool_weights
    map_pool_weights = model.clf.last_map_pool_weights
    assert pool_weights.shape == (1, 3)
    assert negative_pool_weights.shape == (1, 5)
    assert map_pool_weights.shape == (1, 16)
    assert torch.allclose(pool_weights.sum(dim=1), torch.ones(1), atol=1e-6)
    assert torch.allclose(negative_pool_weights.sum(dim=1), torch.ones(1), atol=1e-6)
    assert torch.allclose(map_pool_weights.sum(dim=1), torch.ones(1), atol=1e-6)


def test_interface_model_is_pair_order_invariant_at_eval():
    model = _model().eval()
    z0, z1 = torch.randn(1, 7, 8), torch.randn(1, 6, 8)
    with torch.no_grad():
        logit01 = model.map_predict(InteractionInputs(z0, z1))[1]
        logit10 = model.map_predict(InteractionInputs(z1, z0))[1]
    assert torch.allclose(logit01, logit10, atol=1e-6)


def test_transformer_interface_modes_route_only_selected_query_banks():
    expected = {
        "positive": ((1, 20, 32), True, False),
        "positive_both_head": ((1, 20, 32), True, True),
        "negative": ((1, 22, 32), False, True),
        "negative_both_head": ((1, 22, 32), True, True),
        "both": ((1, 25, 32), True, True),
    }
    for mode, (token_shape, positive_grad, negative_grad) in expected.items():
        model = _model(interface_transformer_mode=mode)
        seen = {}

        def capture(_module, args):
            seen["shape"] = tuple(args[0].shape)

        handle = model.clf.transformer.register_forward_pre_hook(capture)
        try:
            logit = model.map_predict(
                InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
            )[1]
            logit.sum().backward()
        finally:
            handle.remove()

        assert seen["shape"] == token_shape
        feature_count = (
            5 if mode in {"positive_both_head", "negative_both_head", "both"} else 4
        )
        assert model.clf.interaction_head[0].in_features == feature_count * 32
        for pool in (model.clf.map_pool, model.clf.interface_pool):
            assert pool.weight.grad is not None
        assert (model.clf.interface_query.grad is not None) is positive_grad
        assert (
            model.clf.negative_interface_query.grad is not None
        ) is negative_grad


@pytest.mark.parametrize("mode", ["positive_both_head", "negative_both_head", "both"])
def test_combined_head_concatenates_original_and_routed_sources(mode):
    classifier = _model(
        interface_transformer_mode=mode,
        num_interface_tokens=8,
    ).clf.eval()
    seen = {"normalized_banks": []}

    def capture_original(_module, _args, output):
        seen["original"] = output

    def capture_encoded(_module, _args, output):
        seen["encoded"] = output

    def capture_normalized_bank(_module, _args, output):
        seen["normalized_banks"].append(output)

    def capture_head_input(_module, args):
        seen["head_input"] = args[0]

    handles = [
        classifier.original_feature_proj.register_forward_hook(capture_original),
        classifier.transformer.register_forward_hook(capture_encoded),
        classifier.interface_token_norm.register_forward_hook(capture_normalized_bank),
        classifier.interaction_head.register_forward_pre_hook(capture_head_input),
    ]
    sequence_dim = classifier.sequence_proj[0].in_features
    try:
        with torch.no_grad():
            classifier.classify_from_feat(
                torch.randn(2, classifier.feature_dim),
                torch.randn(2, 7, sequence_dim),
                torch.randn(2, 6, sequence_dim),
                torch.randn(2, 8, 5, 4),
            )
    finally:
        for handle in handles:
            handle.remove()

    encoded = seen["encoded"]
    map_end = 1 + classifier.map_token_grid**2
    positive, negative = (
        bank + classifier.token_type[:, 2:3] for bank in seen["normalized_banks"]
    )
    if mode == "positive_both_head":
        positive = encoded[:, map_end:]
    elif mode == "negative_both_head":
        negative = encoded[:, map_end:]
    else:
        positive_end = map_end + classifier.num_interface_tokens
        positive, negative = encoded[:, map_end:positive_end], encoded[:, positive_end:]
    with torch.no_grad():
        map_tokens = encoded[:, 1:map_end]
        pooled_map = (torch.softmax(classifier.map_pool(map_tokens), dim=1) * map_tokens).sum(1)
        pooled_interfaces = [
            (torch.softmax(classifier.interface_pool(tokens), dim=1) * tokens).sum(1)
            for tokens in (positive, negative)
        ]
        expected = torch.cat(
            (encoded[:, 0], seen["original"], pooled_map, *pooled_interfaces), dim=-1
        )
    expected_width = 5 * classifier.d_model
    assert classifier.interaction_head[0].in_features == expected_width
    assert seen["head_input"].shape == (2, expected_width)
    torch.testing.assert_close(seen["head_input"], expected)


def test_combined_head_keeps_original_feature_path_with_fixed_transformer():
    classifier = _model(interface_transformer_mode="negative_both_head").clf.eval()
    sequence_dim = classifier.sequence_proj[0].in_features
    shared_inputs = (
        torch.randn(2, 7, sequence_dim),
        torch.randn(2, 6, sequence_dim),
        torch.randn(2, 8, 5, 4),
    )
    seen = {"head_inputs": []}

    def fix_encoded_tokens(_module, _args, output):
        if "encoded" not in seen:
            seen["encoded"] = output.detach().clone()
        return seen["encoded"]

    def capture_head_input(_module, args):
        seen["head_inputs"].append(args[0].detach().clone())

    handles = [
        classifier.transformer.register_forward_hook(fix_encoded_tokens),
        classifier.interaction_head.register_forward_pre_hook(capture_head_input),
    ]
    original_feat = torch.randn(2, classifier.feature_dim, requires_grad=True)
    try:
        first = classifier.classify_from_feat(original_feat, *shared_inputs)
        second = classifier.classify_from_feat(
            torch.randn_like(original_feat), *shared_inputs
        )
        first.sum().backward()
    finally:
        for handle in handles:
            handle.remove()

    first_head, second_head = seen["head_inputs"]
    width = classifier.d_model
    torch.testing.assert_close(first_head[:, :width], second_head[:, :width])
    torch.testing.assert_close(first_head[:, 2 * width:], second_head[:, 2 * width:])
    assert not torch.allclose(first_head[:, width:2 * width], second_head[:, width:2 * width])
    assert not torch.allclose(first, second)
    for parameter in (original_feat, classifier.original_feature_proj[0].weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert classifier.transformer.layers[0].self_attn.in_proj_weight.grad is None


def test_interface_residue_attentions_are_normalized_and_directionally_aligned():
    model = _model().eval()
    result = model.explain_interface(
        InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
    )
    attention0 = result["protein0_attention"]
    attention1 = result["protein1_attention"]
    negative_attention0 = result["negative_protein0_attention"]
    negative_attention1 = result["negative_protein1_attention"]
    assert attention0.shape == (1, 3, 7)
    assert attention1.shape == (1, 3, 6)
    assert negative_attention0.shape == (1, 5, 7)
    assert negative_attention1.shape == (1, 5, 6)
    assert torch.allclose(attention0.sum(-1), torch.ones(1, 3), atol=1e-6)
    assert torch.allclose(attention1.sum(-1), torch.ones(1, 3), atol=1e-6)
    assert torch.allclose(negative_attention0.sum(-1), torch.ones(1, 5), atol=1e-6)
    assert torch.allclose(negative_attention1.sum(-1), torch.ones(1, 5), atol=1e-6)
    assert torch.all(torch.count_nonzero(attention0, dim=-1) <= 6)
    assert torch.all(torch.count_nonzero(attention1, dim=-1) <= 6)


def test_interface_overlap_loss_reaches_location_predictor():
    model = _model().train()
    model.clear_interface_diversity_terms()
    model.map_predict(InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8)))
    diversity = model.pop_interface_diversity_loss()
    assert diversity.ndim == 0
    assert 0 <= diversity <= 1
    diversity.backward()
    assert model.clf.interface_query.grad is not None


def test_positive_negative_separation_reaches_both_query_banks():
    model = _model().train()
    model.clear_interface_separation_terms()
    model.map_predict_directions(
        InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
    )
    separation = model.pop_interface_separation_loss()
    assert separation.ndim == 0
    assert 0 <= separation <= 1
    separation.backward()
    assert model.clf.interface_query.grad is not None
    assert model.clf.negative_interface_query.grad is not None


@pytest.mark.parametrize("mode", ["positive_both_head", "negative_both_head"])
def test_interface_auxiliary_logit_reaches_interface_tokens(mode):
    model = _model(interface_transformer_mode=mode).train()
    model.clear_interface_aux_logits()
    model.map_predict_directions(
        InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
    )
    positive12, negative12, positive21, negative21 = model.pop_interface_aux_logits()
    for logits in (positive12, negative12, positive21, negative21):
        assert logits.shape == (1,)
    sum(
        logits.mean() for logits in (positive12, negative12, positive21, negative21)
    ).backward()
    assert model.clf.interface_logit_head.weight.grad is not None
    assert model.clf.negative_interface_logit_head.weight.grad is not None
    assert model.clf.interface_pool.weight.grad is not None
    assert model.clf.interface_query.grad is not None
    assert model.clf.negative_interface_query.grad is not None


def test_contact_map_noise_is_training_only():
    model = _model(map_noise_std=0.05)
    extractor = model.clf.feature_extractor
    yhat = torch.randn(2, 8, 5, 4)
    global_feature = torch.randn(2, 128)

    extractor.train()
    train_map1 = extractor.extract_feat(yhat, global_feature)["stage_map"]
    train_map2 = extractor.extract_feat(yhat, global_feature)["stage_map"]
    assert not torch.allclose(train_map1, train_map2)

    extractor.eval()
    eval_map1 = extractor.extract_feat(yhat, global_feature)["stage_map"]
    eval_map2 = extractor.extract_feat(yhat, global_feature)["stage_map"]
    assert torch.allclose(eval_map1, eval_map2)


def test_checkpoint_roundtrip(tmp_path):
    model = _model().eval()
    inputs = InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
    with torch.no_grad():
        expected = model.explain_interface(inputs)["logit"]
    path = tmp_path / "interaction_interface.sav"
    torch.save(model, path)
    restored = torch.load(path, map_location="cpu", weights_only=False).eval()
    with torch.no_grad():
        actual = restored.explain_interface(inputs)["logit"]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("mode", ["negative", "both"])
def test_state_dict_roundtrip(tmp_path, mode):
    model = _model(interface_transformer_mode=mode).eval()
    inputs = InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8))
    with torch.no_grad():
        expected = model.map_predict(inputs)[1]
    path = tmp_path / "interaction_interface_state.pt"
    torch.save(model.state_dict(), path)
    restored = _model(interface_transformer_mode=mode).eval()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        actual = restored.map_predict(inputs)[1]
    torch.testing.assert_close(actual, expected)


def test_main_bce_uses_directional_logits(monkeypatch):
    from types import SimpleNamespace
    from dscript.commands import train_interaction_interface as trainer

    head = torch.nn.Linear(2, 1)
    model = SimpleNamespace()
    feat12 = torch.tensor([[2.0, -1.0], [-3.0, 4.0]], requires_grad=True)
    feat21 = torch.tensor([[1.0, 3.0], [2.0, -2.0]], requires_grad=True)
    pred12, pred21 = head(feat12).flatten(), head(feat21).flatten()
    original = (pred12 + pred21) / 2
    monkeypatch.setattr(
        trainer, "predict_cmap_interaction",
        lambda *a, **kw: (original, feat12, dict(
            logits12=pred12, logits21=pred21, feat12=feat12, feat21=feat21
        )),
    )
    labels = torch.tensor([0.0, 1.0])
    targets = trainer.smooth_labels(labels, 0.05)
    expected = sum(
        torch.nn.functional.binary_cross_entropy_with_logits(pred, targets)
        for pred in (pred12, pred21)
    ) / 2
    loss, _, _, _, logits, terms = trainer.interaction_grad(
        model, ['a', 'b'], ['c', 'd'], labels, {}, use_cuda=False,
        symmetry_lambda=0.0,
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(logits, original)
    loss.backward()
    assert feat12.grad is not None and feat12.grad.abs().sum() > 0
    assert feat21.grad is not None and feat21.grad.abs().sum() > 0
    assert head.weight.grad is not None
