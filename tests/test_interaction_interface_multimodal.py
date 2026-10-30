"""Regression checks for the independent pooled multimodal interface model."""
import unittest
import tempfile
from pathlib import Path
import torch

from dscript.models.contact_torch import ContactCNN
from dscript.models.embedding import FullyConnectedEmbed
from dscript.models.interaction_interface_multimodal import InteractionInputs, ModelInteraction


def make_model(**kwargs):
    return ModelInteraction(
        FullyConnectedEmbed(8, 8, 0.),
        ContactCNN(8, width=3, out_channels=8, attn_pool_size=4, attn_noise_std=0.),
        False, 0., grid_size=4, classifier_d_model=8, contact_max_length=8,
        map_out_channels=8, pooled_dim=4, interface_d_model=16,
        interface_transformer_layers=1, interface_transformer_dropout=0.,
        interface_transformer_mode='negative_both_head', **kwargs,
    ).eval()


def make_inputs():
    pooled = lambda: {k: torch.randn(1, d) for k, d in
                      [('esm', 1280), ('prot', 1024), ('ray', 1280)]}
    return InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8),
                             pooled0=pooled(), pooled1=pooled())


def check_multimodal_channels_and_feature_paths_receive_gradients():
    torch.manual_seed(22)
    model, inputs = make_model(), make_inputs()
    captured = []

    def capture_maps(_module, args):
        args[0].retain_grad()
        captured.append(args[0])
    handle = model.clf.feature_extractor.in_norm.register_forward_pre_hook(capture_maps)
    try:
        model.map_predict(inputs)[1].sum().backward()
    finally:
        handle.remove()
    assert captured[0].shape == (1, 10, 4, 4)
    assert captured[0].grad[:, -2:].abs().sum() > 0
    for projection in model.pooled_projections.values():
        grad = projection[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def check_swap_symmetry_and_checkpoint_roundtrip(tmp_path):
    model, inputs = make_model(), make_inputs()
    with torch.no_grad():
        expected = model.map_predict(inputs)[1]
        torch.testing.assert_close(expected, model.map_predict(model._reverse_inputs(inputs))[1])
        path = tmp_path / 'model.sav'
        torch.save(model, path)
        restored = torch.load(path, weights_only=False)
        torch.testing.assert_close(expected, restored.map_predict(inputs)[1])
        assert torch.isfinite(restored.explain_interface(inputs)['logit']).all()


def check_missing_pooled_inputs_fail_explicitly():
    model = make_model()
    with unittest.TestCase().assertRaisesRegex(ValueError, 'pooled embeddings are required'):
        model.map_predict(InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8)))


def check_ablation_variants_build_and_stay_symmetric():
    torch.manual_seed(22)
    inputs = make_inputs()
    # (modalities, fusion) -> (map channels, global feature dim); d = 32
    expected = {
        ((), 'sum'): (8, 96), (('prot',), 'sum'): (9, 96), (('ray',), 'sum'): (9, 96),
        (('prot', 'ray'), 'sum'): (10, 96), (('prot', 'ray'), 'concat'): (10, 288),
    }
    for (modalities, fusion), (channels, g_dim) in expected.items():
        model = make_model(pooled_modalities=modalities, global_fusion=fusion)
        extractor = model.clf.feature_extractor
        assert extractor.map_g_proj[0].in_features == g_dim, (modalities, fusion)
        captured = []
        handle = extractor.in_norm.register_forward_pre_hook(lambda _m, a: captured.append(a[0]))
        with torch.no_grad():
            logit = model.map_predict(inputs)[1]
            reverse = model.map_predict(model._reverse_inputs(inputs))[1]
        handle.remove()
        assert captured[0].shape[1] == channels, (modalities, fusion)
        torch.testing.assert_close(logit, reverse)
    # The ESM2-only baseline must not need the pooled cache at all.
    baseline = make_model(pooled_modalities=())
    with torch.no_grad():
        baseline.map_predict(InteractionInputs(torch.randn(1, 7, 8), torch.randn(1, 6, 8)))
    with unittest.TestCase().assertRaisesRegex(ValueError, 'Unknown pooled modalities'):
        make_model(pooled_modalities=('esm',))


class MultimodalTests(unittest.TestCase):
    def test_gradients(self):
        check_multimodal_channels_and_feature_paths_receive_gradients()

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            check_swap_symmetry_and_checkpoint_roundtrip(Path(directory))

    def test_missing(self):
        check_missing_pooled_inputs_fail_explicitly()

    def test_ablation_variants(self):
        check_ablation_variants_build_and_stay_symmetric()


if __name__ == '__main__':
    unittest.main()
