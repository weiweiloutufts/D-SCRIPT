"""Train the bidirectional contact model with learned interface latent tokens."""

from __future__ import annotations

import argparse

import torch.nn.functional as F

from . import train_res_bidirect_att_contact as _base
from ..models.interaction_res_bidirect_att_contact_interface import (
    InteractionInputs,
    ModelInteraction,
)

TrainArguments = _base.TrainArguments
_MODEL_CONFIG = {}


class ConfiguredModelInteraction(ModelInteraction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, **_MODEL_CONFIG)


class InterfaceDiversityObjective:
    """Plain supervised BCE plus interface auxiliary terms; no EMA or mixup."""

    def __init__(self, args):
        self.args = args

    def __call__(self, model, *args, **kwargs):
        model.clear_interface_diversity_terms()
        model.clear_interface_separation_terms()
        model.clear_interface_aux_logits()
        loss, correct, mse, batch_size, logits, terms = _base.interaction_grad(
            model, *args, **kwargs
        )
        directional_interface_logits = model.pop_interface_aux_logits()
        if directional_interface_logits is None:
            interface_logit_loss = loss.new_zeros(())
        else:
            positive12, negative12, positive21, negative21 = (
                directional_interface_logits
            )
            labels = args[2].to(device=loss.device, dtype=loss.dtype).view(-1)
            targets = _base.smooth_labels(labels, smoothing=0.05)
            negative_targets = 1.0 - targets
            positive_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(positive12.float(), targets.float())
                + F.binary_cross_entropy_with_logits(
                    positive21.float(), targets.float()
                )
            )
            negative_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(
                    negative12.float(), negative_targets.float()
                )
                + F.binary_cross_entropy_with_logits(
                    negative21.float(), negative_targets.float()
                )
            )
            interface_logit_loss = 0.5 * (positive_loss + negative_loss)
        weighted_interface_logit = (
            self.args.interface_logit_lambda * interface_logit_loss
        )
        diversity = model.pop_interface_diversity_loss()
        weighted_diversity = self.args.interface_diversity_lambda * diversity
        separation = model.pop_interface_separation_loss()
        weighted_separation = self.args.interface_separation_lambda * separation
        loss = (
            loss + weighted_interface_logit + weighted_diversity + weighted_separation
        )
        terms["interface_logit_loss"] = float(interface_logit_loss.detach())
        terms["weighted_interface_logit_loss"] = float(
            weighted_interface_logit.detach()
        )
        terms["interface_attention_overlap"] = float(diversity.detach())
        terms["weighted_interface_diversity"] = float(weighted_diversity.detach())
        terms["interface_attention_separation"] = float(separation.detach())
        terms["weighted_interface_separation"] = float(weighted_separation.detach())
        terms["total_loss"] = float(loss.detach())
        return loss, correct, mse, batch_size, logits, terms


def add_args(parser):
    _base.add_args(parser)
    group = parser.add_argument_group("Interface latent transformer")
    group.add_argument("--interface-d-model", type=int, default=128)
    group.add_argument("--num-interface-tokens", type=int, default=4)
    group.add_argument(
        "--num-negative-interface-tokens",
        type=int,
        default=16,
        help="number of learned non-interaction interface queries (default: 16)",
    )
    group.add_argument(
        "--interface-transformer-mode",
        choices=(
            "positive",
            "positive_both_head",
            "negative",
            "negative_both_head",
            "both",
        ),
        default="negative",
        help="which interface bank enters the transformer (default: negative)",
    )
    group.add_argument("--interface-transformer-layers", type=int, default=2)
    group.add_argument("--interface-transformer-heads", type=int, default=4)
    group.add_argument("--interface-transformer-dropout", type=float, default=0.1)
    group.add_argument("--interface-map-token-grid", type=int, default=4)
    group.add_argument(
        "--interface-latent-dim",
        type=int,
        default=64,
        help="deprecated compatibility option; the joint residual head uses interface-d-model width",
    )
    group.add_argument(
        "--map-noise-std",
        type=float,
        default=0.05,
        help="Gaussian noise std after contact-map normalization during training (default: 0.05)",
    )
    group.add_argument(
        "--interface-hard-topk",
        type=int,
        default=4,
        help="number of discrete contact-grid cells selected per interface token (default: 4)",
    )
    group.add_argument(
        "--interface-neighborhood-radius",
        type=int,
        default=0,
        help="expand each selected residue by this many sequence neighbors on each side (default: 0)",
    )
    group.add_argument(
        "--interface-cross-protein-attention",
        action="store_true",
        help="contextualize each protein's residues by attending to the other protein",
    )
    group.add_argument(
        "--interface-attention-temperature",
        type=float,
        default=0.5,
        help="soft-gradient temperature behind hard top-k selection (default: 0.5)",
    )
    group.add_argument(
        "--interface-logit-lambda",
        type=float,
        default=0.2,
        help="weight for auxiliary BCE from pooled interface tokens (default: 0.2)",
    )
    group.add_argument(
        "--interface-diversity-lambda",
        type=float,
        default=0.05,
        help="penalty on spatial overlap between interface-token maps (default: 0.05)",
    )
    group.add_argument(
        "--interface-separation-lambda",
        type=float,
        default=0.05,
        help="penalty on positive/negative interface attention overlap (default: 0.05)",
    )


def main(args):
    if args.interface_diversity_lambda < 0:
        raise ValueError("--interface-diversity-lambda must be non-negative")
    if args.interface_logit_lambda < 0:
        raise ValueError("--interface-logit-lambda must be non-negative")
    if args.interface_separation_lambda < 0:
        raise ValueError("--interface-separation-lambda must be non-negative")
    if args.map_noise_std < 0:
        raise ValueError("--map-noise-std must be non-negative")
    args.plain_supervised = True
    _MODEL_CONFIG.update(
        map_noise_std=args.map_noise_std,
        interface_d_model=args.interface_d_model,
        num_interface_tokens=args.num_interface_tokens,
        num_negative_interface_tokens=args.num_negative_interface_tokens,
        interface_transformer_mode=args.interface_transformer_mode,
        interface_transformer_layers=args.interface_transformer_layers,
        interface_transformer_heads=args.interface_transformer_heads,
        interface_transformer_dropout=args.interface_transformer_dropout,
        interface_hard_topk=args.interface_hard_topk,
        interface_neighborhood_radius=args.interface_neighborhood_radius,
        interface_cross_protein_attention=args.interface_cross_protein_attention,
        interface_attention_temperature=args.interface_attention_temperature,
        interface_latent_dim=args.interface_latent_dim,
        interface_map_token_grid=args.interface_map_token_grid,
    )
    _base.InteractionInputs = InteractionInputs
    _base.ModelInteraction = ConfiguredModelInteraction
    _base.TrainingObjective = InterfaceDiversityObjective
    _base.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    main(parser.parse_args())
