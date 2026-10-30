"""Train the independent ESM2/ProtT5/Raygun interface model."""

from __future__ import annotations
import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_optimizer as optim
import wandb
from sklearn.metrics import average_precision_score as average_precision
from torch.autograd import Variable
import os
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingWarmRestarts, SequentialLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from .. import __version__
from ..fasta import parse_dict
from ..foldseek import (
    Foldseek3diContext,
    build_backbone_vocab,
    fold_vocab,
    get_foldseek_onehot,
)
from ..glider import glide_compute_map, glider_score
from ..models.contact_torch import ContactCNN
from ..models.embedding import FullyConnectedEmbed
from ..models.interaction_interface_multimodal import InteractionInputs, ModelInteraction
from ..parallel_embedding_loader import (
    add_batch_dim_if_needed,
    LazyEmbeddingStore,
)
from ..utils import (
    PairedDataset,
    collate_paired_sequences,
    log,
)


from ..pooled_embedding_store import PooledEmbeddingStore

_POOLED_STORE = None
_MODEL_CONFIG = {}


class ConfiguredModelInteraction(ModelInteraction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, **_MODEL_CONFIG)


class InterfaceObjective:
    """Main BCE plus interface auxiliary terms."""

    def __init__(self, args):
        self.args = args

    def __call__(self, model, *args, **kwargs):
        model.clear_interface_diversity_terms()
        model.clear_interface_separation_terms()
        model.clear_interface_aux_logits()
        loss, correct, mse, batch_size, logits, terms = interaction_grad(
            model,
            *args,
            **kwargs,
        )
        directional_interface_logits = model.pop_interface_aux_logits()
        if directional_interface_logits is None:
            interface_logit_loss = loss.new_zeros(())
        else:
            positive12, negative12, positive21, negative21 = (
                directional_interface_logits
            )
            labels = args[2].to(device=loss.device, dtype=loss.dtype).view(-1)
            targets = smooth_labels(labels, smoothing=0.05)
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



class TrainArguments(NamedTuple):
    cmd: str
    device: int
    train: str
    test: str
    embedding: str
    no_augment: bool
    input_dim: int
    projection_dim: int
    dropout: float
    hidden_dim: int
    kernel_width: int
    grid_size: int
    classifier_d_model: int
    contact_max_length: int
    map_out_channels: int
    no_w: bool
    no_sigmoid: bool
    do_pool: bool
    pool_width: int
    num_epochs: int
    batch_size: int
    weight_decay: float
    lr: float
    run_tt: bool
    glider_weight: float
    glider_thresh: float
    outfile: str | None
    save_prefix: str | None
    checkpoint: str | None
    seed: int | None
    use_lookahead: bool
    symmetry_lambda: float
    allow_prostt5: bool
    prostt5_dir: str | None
    prostt5_dim: int
    func: Callable[[TrainArguments], None]


def _grad_l2_norm(params) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def _module_grad_norm(named_params, pattern: str | tuple[str, ...]) -> float:
    patterns = (pattern,) if isinstance(pattern, str) else pattern
    total = 0.0
    for name, param in named_params:
        # Classifier variants may wrap the original PairClassifierTokens under
        # ``clf.feature_extractor``. Canonicalizing that transparent wrapper
        # keeps the existing diagnostic names meaningful for both layouts.
        canonical_name = name.replace(".feature_extractor", "")
        if any(item in canonical_name for item in patterns) and param.grad is not None:
            total += param.grad.data.norm(2).item() ** 2
    return total ** 0.5


def add_args(parser):
    parser.add_argument("--pooled-cache", required=True)
    parser.add_argument("--pooled-dim", type=int, default=32)
    parser.add_argument(
        "--pooled-modalities", default="prot,ray",
        help="comma-separated pooled modalities fused with ESM2 (prot, ray); empty for ESM2 only",
    )
    parser.add_argument(
        "--global-fusion", choices=("sum", "concat"), default="concat",
        help="combine per-modality add/mul/abs terms by summing or concatenating",
    )
    """
    Create parser for command line utility.

    :meta private:
    """

    data_grp = parser.add_argument_group("Data")
    proj_grp = parser.add_argument_group("Projection Module")
    contact_grp = parser.add_argument_group("Contact Module")
    inter_grp = parser.add_argument_group("Interaction Module")
    train_grp = parser.add_argument_group("Training")
    misc_grp = parser.add_argument_group("Output and Device")
    foldseek_grp = parser.add_argument_group("Foldseek related commands")
    prostt5_grp = parser.add_argument_group("ProstT5 related commands")

    # Data
    data_grp.add_argument("--train", required=True, help="list of training pairs")
    data_grp.add_argument(
        "--test", required=True, help="list of validation/testing pairs"
    )
    # Embedding Directory
    data_grp.add_argument(
        "--embedding",
        required=True,
        help="directory containing per-protein `.pt` embeddings or HDF5 file with embeddings",
    )
    data_grp.add_argument(
        "--no-augment",
        action="store_true",
        help="deprecated compatibility flag; this model evaluates both orders internally",
    )

    # Embedding model
    proj_grp.add_argument(
        "--input-dim",
        type=int,
        default=1280,
        help="dimension of input language model embedding (per amino acid) (default: 1280), ESM-2 650M: 1280;ESM-C 600M: 1152",
    )
    proj_grp.add_argument(
        "--projection-dim",
        type=int,
        default=100,
        help="dimension of embedding projection layer (default: 100)",
    )
    proj_grp.add_argument(
        "--dropout-p",
        type=float,
        default=0.5,
        help="parameter p for embedding dropout layer (default: 0.5)",
    )

    # Contact model
    contact_grp.add_argument(
        "--hidden-dim",
        type=int,
        default=50,
        help="number of hidden units for comparison layer in contact prediction (default: 50)",
    )
    contact_grp.add_argument(
        "--kernel-width",
        type=int,
        default=7,
        help="width of convolutional filter for contact prediction (default: 7)",
    )
    contact_grp.add_argument(
        "--map-out-channels",
        type=int,
        default=8,
        help="number of contact_torch output channels (default: 8)",
    )
    inter_grp.add_argument(
        "--grid-size",
        type=int,
        default=100,
        help="pooled grid size for the residual map classifier (default: 100)",
    )
    inter_grp.add_argument(
        "--classifier-d-model",
        type=int,
        default=64,
        help="hidden width for PairClassifierTokens (default: 64)",
    )

    # Interaction Model
    inter_grp.add_argument(
        "--no-w",
        action="store_true",
        help="no use of weight matrix in interaction prediction model",
    )
    inter_grp.add_argument(
        "--no-sigmoid",
        action="store_true",
        help="no use of sigmoid activation at end of interaction model",
    )
    inter_grp.add_argument(
        "--do-pool",
        action="store_true",
        help="use max pool layer in interaction prediction model",
    )
    inter_grp.add_argument(
        "--pool-width",
        type=int,
        default=9,
        help="size of max-pool in interaction model (default: 9)",
    )
    inter_grp.add_argument(
        "--contact-max-length",
        type=int,
        default=512,
        help=(
            "maximum residue bins per protein in the contact-map branch; "
            "longer embeddings are adaptively averaged (default: 512)"
        ),
    )

    # Training
    train_grp.add_argument(
        "--num-epochs",
        type=int,
        default=10,
        help="number of epochs (default: 10)",
    )

    train_grp.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="minibatch size (default: 25)",
    )
    train_grp.add_argument(
        "--weight-decay",
        type=float,
        default=0,
        help="L2 regularization (default: 0)",
    )
    train_grp.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="learning rate (default: 0.001)",
    )
    train_grp.add_argument(
        "--use-lookahead",
        action="store_true",
        help="wrap the base AdamW optimizer with Lookahead",
    )
    train_grp.add_argument(
        "--symmetry-lambda",
        type=float,
        default=1.0,
        help="weight for MSE consistency between predictions for (protein1, protein2) and (protein2, protein1) (default: 1.0)",
    )
    # Topsy-Turvy
    train_grp.add_argument(
        "--topsy-turvy",
        dest="run_tt",
        action="store_true",
        help="run in Topsy-Turvy mode -- use top-down GLIDER scoring to guide training",
    )
    train_grp.add_argument(
        "--glider-weight",
        dest="glider_weight",
        type=float,
        default=0.2,
        help="weight on the GLIDER accuracy objective (default: 0.2)",
    )
    train_grp.add_argument(
        "--glider-thresh",
        dest="glider_thresh",
        type=float,
        default=0.925,
        help="threshold beyond which GLIDER scores treated as positive edges (0 < gt < 1) (default: 0.925)",
    )

    # Output
    misc_grp.add_argument("-o", "--outfile", help="output file path (default: stdout)")
    misc_grp.add_argument("--save-prefix", help="path prefix for saving models")
    misc_grp.add_argument(
        "-d", "--device", type=int, default=-1, help="compute device to use"
    )
    misc_grp.add_argument(
        "--checkpoint", help="checkpoint model to start training from"
    )
    misc_grp.add_argument("--seed", help="Set random seed", type=int)
    misc_grp.add_argument(
        "--log_wandb", action="store_true", help="Log metrics to Weights and Biases"
    )
    misc_grp.add_argument(
        "--wandb-entity", default=None, help="Weights and Biases entity name"
    )
    misc_grp.add_argument(
        "--wandb-project", default=None, help="Weights and Biases project name"
    )

    ## Foldseek arguments
    foldseek_grp.add_argument(
        "--allow_foldseek",
        default=False,
        action="store_true",
        help="If set to true, adds the foldseek one-hot representation",
    )
    foldseek_grp.add_argument(
        "--foldseek_fasta",
        help="foldseek fasta file containing the foldseek representation",
    )
    foldseek_grp.add_argument(
        "--allow_backbone3di",
        default=False,
        action="store_true",
        help="If set to true, adds the 12 state one-hot representation",
    )
    foldseek_grp.add_argument(
        "--backbone3di_fasta",
        help="FASTA file containing the 12 state representation",
    )

    ## ProstT5 arguments
    prostt5_grp.add_argument(
        "--allow_prostt5",
        default=False,
        action="store_true",
        help="If set to true, use ProstT5 embeddings instead of ESM2",
    )
    prostt5_grp.add_argument(
        "--prostt5_dir",
        help="Directory containing ProstT5 embeddings for proteins",
    )
    prostt5_grp.add_argument(
        "--prostt5_dim",
        type=int,
        default=512,
        help="Dimension of ProstT5 embeddings (default: 512), used as input to FullyConnectedEmbed",
    )

    group = parser.add_argument_group("Interface latent transformer")
    group.add_argument(
        "--interface-residue-position-encoding", choices=("none", "sinusoidal"),
        default="none",
        help="position encoding on projected residues before query selection",
    )
    group.add_argument(
        "--interface-positive-hard-topk", type=int, default=None,
        help="residues selected per positive query (default: interface-hard-topk)",
    )
    group.add_argument(
        "--interface-negative-hard-topk", type=int, default=None,
        help="residues selected per negative query (default: interface-hard-topk)",
    )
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
        default=0.0,
        help="penalty on spatial overlap between interface-token maps (default: 0.0)",
    )
    group.add_argument(
        "--interface-separation-lambda",
        type=float,
        default=0.0,
        help="penalty on positive/negative interface attention overlap (default: 0.0)",
    )

    return parser


def predict_cmap_interaction(
    model,
    n0,
    n1,
    tensors,
    use_cuda,
    structural_context=None,
    require_grad=False,
):
    b = len(n0)

    # mode + grad context BEFORE running the model
    if require_grad:
        model.train()
        ctx = torch.enable_grad()
    else:
        model.eval()
        ctx = torch.no_grad()

    def _maybe_cuda(x):
        return x.cuda() if (use_cuda and x is not None) else x

    def _predict_one(i):
        z_a = add_batch_dim_if_needed(tensors[n0[i]])
        z_b = add_batch_dim_if_needed(tensors[n1[i]])
        z_a, z_b = _maybe_cuda(z_a), _maybe_cuda(z_b)

        f_a = f_b = b_a = b_b = None

        if structural_context is not None and structural_context.allow_foldseek:
            f_a = get_foldseek_onehot(
                n0[i], z_a.shape[1],
                structural_context.fold_record,
                structural_context.fold_vocab,
            ).unsqueeze(0)
            f_b = get_foldseek_onehot(
                n1[i], z_b.shape[1],
                structural_context.fold_record,
                structural_context.fold_vocab,
            ).unsqueeze(0)
            f_a, f_b = _maybe_cuda(f_a), _maybe_cuda(f_b)

        if structural_context is not None and structural_context.allow_backbone3di:
            b_a = get_foldseek_onehot(
                n0[i], z_a.shape[1],
                structural_context.backbone_record,
                structural_context.backbone_vocab,
            ).unsqueeze(0)
            b_b = get_foldseek_onehot(
                n1[i], z_b.shape[1],
                structural_context.backbone_record,
                structural_context.backbone_vocab,
            ).unsqueeze(0)
            b_a, b_b = _maybe_cuda(b_a), _maybe_cuda(b_b)

        forward_outputs, reverse_outputs = model.map_predict_directions(
            InteractionInputs(
                z_a, z_b,
                pooled0=_POOLED_STORE.get(n0[i]), pooled1=_POOLED_STORE.get(n1[i]),
                embed_foldseek=(structural_context is not None and structural_context.allow_foldseek),
                f0=f_a, f1=f_b,
                embed_backbone=(structural_context is not None and structural_context.allow_backbone3di),
                b0=b_a, b1=b_b,
            )
        )
        _, logit12, feat12 = forward_outputs
        _, logit21, feat21 = reverse_outputs
        logit = 0.5 * (logit12 + logit21)
        feat = 0.5 * (feat12 + feat21)
        return (
            logit.reshape(-1), feat,
            logit12.reshape(-1), logit21.reshape(-1),
            feat12, feat21,
        )

    with ctx:
        pair_outputs = tuple(_predict_one(i) for i in range(b))
        logits, feat, logits12, logits21, feat12, feat21 = (
            torch.cat(parts, dim=0) for parts in zip(*pair_outputs)
        )
        aux = {
            "logits12": logits12,
            "logits21": logits21,
            "feat12": feat12,
            "feat21": feat21,
        }

    return logits, feat, aux


def predict_interaction(model, n0, n1, tensors, use_cuda, structural_context=None):
    logits, _, _ = predict_cmap_interaction(
        model, n0, n1, tensors, use_cuda, structural_context
    )
    return logits


def smooth_labels(labels, smoothing=0.1):
    return labels * (1 - smoothing) + 0.5 * smoothing


def interaction_grad(
    model,
    n0,
    n1,
    y,
    tensors,
    run_tt=False,
    glider_weight=0,
    glider_map=None,
    glider_mat=None,
    use_cuda=True,
    structural_context=None,
    symmetry_lambda=1.0,
):
    logits_used, feat, aux = predict_cmap_interaction(
        model,
        n0,
        n1,
        tensors,
        use_cuda,
        structural_context,
        require_grad=True,
    )
    b = len(n0)
    y = (y.cuda() if use_cuda else y).float().view(-1)
    pred12 = aux["logits12"].view(-1).float()
    pred21 = aux["logits21"].view(-1).float()
    logits_used = logits_used.view(-1).float()

    targets = smooth_labels(y, smoothing=0.05)
    classification_loss12 = F.binary_cross_entropy_with_logits(pred12, targets)
    classification_loss21 = F.binary_cross_entropy_with_logits(pred21, targets)
    classification_loss = 0.5 * (classification_loss12 + classification_loss21)
    glider_loss12 = logits_used.new_zeros(())
    glider_loss21 = logits_used.new_zeros(())
    glider_loss = logits_used.new_zeros(())
    supervised_loss = classification_loss
    if run_tt:
        g_score = torch.tensor(
            [glider_score(n0[i], n1[i], glider_map, glider_mat) for i in range(b)],
            dtype=torch.float32,
            device=logits_used.device,
        )
        glider_loss12 = F.binary_cross_entropy_with_logits(pred12, g_score)
        glider_loss21 = F.binary_cross_entropy_with_logits(pred21, g_score)
        glider_loss = 0.5 * (glider_loss12 + glider_loss21)
        supervised_loss = (
            glider_weight * glider_loss
            + (1.0 - glider_weight) * classification_loss
        )

    primary_loss = supervised_loss

    # Symmetry regularization.
    symmetry_penalty = F.mse_loss(pred12, pred21)
    weighted_symmetry_loss = symmetry_lambda * symmetry_penalty
    
    
    # Total Loss
    loss = primary_loss + weighted_symmetry_loss

    # -----------------------------
    # Metrics
    # -----------------------------
    with torch.no_grad():
        p_prob = torch.sigmoid(logits_used.view(-1))  # [B]
        y_metrics = y.to(logits_used.device)
        correct = ((p_prob > 0.5).float() == y_metrics).sum().item()
        mse = ((y_metrics - p_prob) ** 2).mean().item()
        assert torch.isfinite(logits_used).all()

    loss_terms = {
        "classification_loss12": float(classification_loss12.detach().item()),
        "classification_loss21": float(classification_loss21.detach().item()),
        "classification_loss": float(classification_loss.detach().item()),
        "supervised_loss": float(supervised_loss.detach().item()),
        "primary_loss": float(primary_loss.detach().item()),
        "symmetry_loss": float(symmetry_penalty.detach().item()),
        "weighted_symmetry_loss": float(weighted_symmetry_loss.detach().item()),
        "total_loss": float(loss.detach().item()),
    }
    return loss, correct, mse, b, logits_used, loss_terms


def interaction_eval(
    model,
    test_iterator,
    tensors,
    use_cuda,
    structural_context=None,
):
    """
    Evaluate test data set performance.

    :param model: Model to be trained
    :type model: dscript.models.interaction_res.ModelInteraction
    :param test_iterator: Test data iterator
    :type test_iterator: torch.utils.data.DataLoader
    :param tensors: Dictionary of protein names to embeddings
    :type tensors: dict[str, torch.Tensor]
    :param use_cuda: Whether to use GPU
    :type use_cuda: bool

    :return: (Loss, number correct, mean square error, precision, recall, F1 Score, AUPR)
    :rtype: (torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor)
    """
    p_hat_list = []
    y_list = []

    dir_loss_terms = []

    for n0, n1, y in test_iterator:
        logits, _, aux = predict_cmap_interaction(
            model, n0, n1, tensors, use_cuda, structural_context
        )
        y_batch = y.view(-1).float().to(logits.device)
        pred12 = aux["logits12"].view(-1).float()
        pred21 = aux["logits21"].view(-1).float()
        logits = logits.view(-1).float()
        dir_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(pred12, y_batch, reduction="sum")
            + F.binary_cross_entropy_with_logits(pred21, y_batch, reduction="sum")
        )

        p_hat_list.append(logits.view(-1))   # force [B]
        y_list.append(y.view(-1))            # force [B]
        dir_loss_terms.append(dir_loss)

    logits = torch.cat(p_hat_list, dim=0)    # [N]
    y = torch.cat(y_list, dim=0).float()     # [N]

    device = logits.device
    y = y.to(device)

    # Match the directional training objective while keeping probability
    # metrics on the deploy-time symmetric averaged logit.
    loss = torch.stack(dir_loss_terms).sum() / y.numel()

    with torch.no_grad():
        p = torch.sigmoid(logits)            # [N] probabilities

        pred = (p > 0.5).float()
        correct = (pred == y).sum().item()

        # MSE should be on probabilities vs labels (not logits)
        mse = torch.mean((y - p) ** 2).item()

        tp = torch.sum(pred * y).item()
        fp = torch.sum(pred * (1 - y)).item()
        fn = torch.sum((1 - pred) * y).item()
        

        pr = tp / (tp + fp + 1e-8)
        re = tp / (tp + fn + 1e-8)
        f1 = 2 * pr * re / (pr + re + 1e-8)
        

    # --- AUPR: use probs (recommended)
    y_np = y.detach().cpu().numpy()
    p_np = p.detach().cpu().numpy()
    aupr = average_precision(y_np, p_np)

    return loss, correct, mse, pr, re, f1, aupr


def split_params_by_prefix(model, prefix: str):
    hi, lo = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (hi if n.startswith(prefix) else lo).append(p)
    return hi, lo


class LRRestarter:
    def __init__(
        self, optimizer, initial_T_max, restart_T_max, patience, start_restart_epoch
    ):
        self.optimizer = optimizer
        self.initial_T_max = initial_T_max
        self.restart_T_max = restart_T_max
        self.patience = patience
        self.start_restart_epoch = start_restart_epoch

        self.scheduler = CosineAnnealingLR(
            optimizer, T_max=self.initial_T_max, eta_min=5e-5
        )
        self.best_score = None
        self.epochs_since_improvement = 0
        self.last_restart_epoch = 0

    def step(self):
        self.scheduler.step()

    def update(self, val_score, epoch):
        if self.best_score is None or val_score > self.best_score + 0.001:
            self.best_score = val_score
            self.epochs_since_improvement = 0
            return False  # no restart
        else:
            self.epochs_since_improvement += 1

            if (
                epoch >= self.start_restart_epoch
                and self.epochs_since_improvement >= self.patience
            ):
                print(f"🔁 Restarting LR at epoch {epoch+1} due to no improvement")
                self.scheduler = CosineAnnealingLR(
                    self.optimizer, T_max=self.restart_T_max, eta_min=5e-5
                )
                self.epochs_since_improvement = 0
                self.last_restart_epoch = epoch
                return True  # did restart

        return False


def _count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def _log_parameter_summary(model, output):
    total_params, trainable_params = _count_parameters(model)
    log(
        f"Model parameters: total={total_params:,}, trainable={trainable_params:,}, frozen={total_params - trainable_params:,}",
        file=output,
    )

    for module_name, module in model.named_children():
        module_total, module_trainable = _count_parameters(module)
        log(
            f"\t{module_name}: total={module_total:,}, trainable={module_trainable:,}",
            file=output,
        )


def _sync_cuda(use_cuda):
    if use_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def _format_duration(seconds):
    total_seconds = max(float(seconds), 0.0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"


def train_model(args, output):
    overall_start_time = time.perf_counter()
    total_inference_time = 0.0

    if args.symmetry_lambda < 0:
        raise ValueError("--symmetry-lambda must be non-negative")

    if args.log_wandb:
        run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=args.wandb_entity,
            # Set the wandb project where this run will be logged.
            project=args.wandb_project,
            # Track hyperparameters and run metadata.
            config=vars(args),
        )

    # Create data sets
    batch_size = args.batch_size
    use_cuda = (args.device > -1) and torch.cuda.is_available()
    train_fi = args.train
    test_fi = args.test

    emb_path = Path(args.embedding)

    if emb_path.is_dir():
        embedding_mode = "pt_dir"
        log(f"Embedding path is a directory: {emb_path}")
    elif emb_path.is_file():
        # Could be HDF5 or something else
        if h5py.is_hdf5(str(emb_path)):
            embedding_mode = "hdf5"
            log(f"Embedding path is an HDF5 file: {emb_path}")
        else:
            raise ValueError(
                f"Embedding file is not HDF5 and not a directory: {emb_path}"
            )
    else:
        raise FileNotFoundError(f"Embedding path does not exist: {emb_path}")

    ########## Foldseek code #########################

    def load_records(enabled=False, fasta_path=""):
        if not enabled:
            return {}
        assert fasta_path is not None
        return parse_dict(fasta_path)

    allow_foldseek = args.allow_foldseek
    allow_backbone3di = args.allow_backbone3di

    fold_record = load_records(allow_foldseek, args.foldseek_fasta)
    backbone_record = load_records(allow_backbone3di, args.backbone3di_fasta)

    backbone_vocab = build_backbone_vocab()

    foldseek3dicontext = Foldseek3diContext(
        # foldseek info
        allow_foldseek=allow_foldseek,
        fold_record=fold_record,
        fold_vocab=fold_vocab,
        # backbone info
        allow_backbone3di=allow_backbone3di,
        backbone_record=backbone_record,
        backbone_vocab=backbone_vocab,
    )

    ##################################################

    ########## ProstT5 code ##########################
    allow_prostt5 = args.allow_prostt5
    
    if allow_prostt5:
        if args.prostt5_dir is None:
            raise ValueError("--prostt5_dir must be specified when --allow_prostt5 is set")
        prostt5_path = Path(args.prostt5_dir)
        if not prostt5_path.is_dir():
            raise FileNotFoundError(f"ProstT5 directory does not exist: {prostt5_path}")
        log(f"ProstT5 embeddings will be loaded from: {prostt5_path}", file=output)

    ##################################################

    train_df = pd.read_csv(train_fi, sep="\t", header=None)
    train_df.columns = ["prot1", "prot2", "label"]

    # Do not duplicate (A, B) as (B, A): the model computes both orders in
    # map_predict_directions during every forward pass.
    train_p1 = train_df["prot1"]
    train_p2 = train_df["prot2"]
    train_y = torch.from_numpy(train_df["label"].values)

    train_dataset = PairedDataset(train_p1, train_p2, train_y)
    train_iterator = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=collate_paired_sequences,
        shuffle=True,
    )

    log(f"Loaded {len(train_p1)} training pairs", file=output)
    output.flush()

    test_df = pd.read_csv(test_fi, sep="\t", header=None)
    test_df.columns = ["prot1", "prot2", "label"]
    test_p1 = test_df["prot1"]
    test_p2 = test_df["prot2"]
    test_y = torch.from_numpy(test_df["label"].values)

    test_dataset = PairedDataset(test_p1, test_p2, test_y)
    test_iterator = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=collate_paired_sequences,
        shuffle=False,
    )

    log(f"Loaded {len(test_p1)} test pairs", file=output)
    log("Loading embeddings...", file=output)
    output.flush()
    test_size = len(test_dataset)

    all_proteins = set(train_p1).union(train_p2).union(test_p1).union(test_p2)

    # Validate embeddings and load on demand to avoid preloading the full corpus.
    if allow_prostt5:
        log(f"Validating ProstT5 embeddings from {args.prostt5_dir}...", file=output)
        embeddings = LazyEmbeddingStore(
            prostt5_path,
            all_proteins,
            mode="pt_dir",
            cache_size=256,
            num_workers=4,
        )
    else:
        if embedding_mode == "pt_dir":
            log(f"Validating embeddings from {emb_path} for lazy loading...", file=output)
            embeddings = LazyEmbeddingStore(
                emb_path,
                all_proteins,
                mode="pt_dir",
                cache_size=256,
                num_workers=4,
            )
        elif embedding_mode == "hdf5":
            log(f"Validating HDF5 embeddings from {emb_path} for lazy loading...", file=output)
            embeddings = LazyEmbeddingStore(
                emb_path,
                all_proteins,
                mode="hdf5",
                cache_size=256,
            )

    # Topsy-Turvy
    run_tt = args.run_tt
    glider_weight = args.glider_weight
    glider_thresh = args.glider_thresh * 100

    if run_tt:
        log("Running D-SCRIPT Topsy-Turvy:", file=output)
        log(f"\tglider_weight: {glider_weight}", file=output)
        log(f"\tglider_thresh: {glider_thresh}th percentile", file=output)
        log("Computing GLIDER matrix...", file=output)
        output.flush()

        glider_mat, glider_map = glide_compute_map(
            train_df[train_df.iloc[:, 2] == 1], thres_p=glider_thresh
        )
    else:
        glider_mat, glider_map = (None, None)

    # Create embedding model
    projection_dim = args.projection_dim
    dropout_p = args.dropout_p
    
    if allow_prostt5:
        # Using ProstT5 as input (512 dim by default)
        input_dim = args.prostt5_dim
        log("Using ProstT5 embeddings - projecting from ProstT5 dimension", file=output)
        log(f"\tInput dimension (ProstT5): {input_dim}", file=output)
    else:
        # Using ESM2 or other embeddings as input (1280 dim by default)
        input_dim = args.input_dim
        log("Using ESM2 embeddings - projecting from ESM2 dimension", file=output)
        log(f"\tInput dimension (ESM2): {input_dim}", file=output)
    
    embedding_model = FullyConnectedEmbed(input_dim, projection_dim, dropout=dropout_p)
    log("Initializing embedding model with:", file=output)
    log(f"\tprojection_dim: {projection_dim}", file=output)
    log(f"\tdropout_p: {dropout_p}", file=output)

    # Create contact model
    hidden_dim = args.hidden_dim
    kernel_width = args.kernel_width
    log("Initializing contact model with:", file=output)
    log(f"\thidden_dim: {hidden_dim}", file=output)
    log(f"\tkernel_width: {kernel_width}", file=output)

    proj_dim = projection_dim
    if allow_foldseek:
        proj_dim += len(fold_vocab)
    if allow_backbone3di:
        proj_dim += len(backbone_vocab)
    map_out_channels = args.map_out_channels
    contact_model = ContactCNN(
        proj_dim,
        hidden_dim,
        kernel_width,
        out_channels=map_out_channels,
    )

    # Create the full model
    do_w = not args.no_w
    do_pool = args.do_pool
    pool_width = args.pool_width
    grid_size = args.grid_size
    classifier_d_model = args.classifier_d_model
    contact_max_length = args.contact_max_length
    do_sigmoid = not args.no_sigmoid
    prostt5_dim = args.prostt5_dim
    log("Initializing interaction model with:", file=output)
    log(f"\tdo_poool: {do_pool}", file=output)
    log(f"\tpool_width: {pool_width}", file=output)
    log(f"\tgrid_size: {grid_size}", file=output)
    log(f"\tclassifier_d_model: {classifier_d_model}", file=output)
    log(f"\tcontact_max_length: {contact_max_length}", file=output)
    log(f"\tmap_out_channels: {map_out_channels}", file=output)
    log(f"\tdo_w: {do_w}", file=output)
    log(f"\tdo_sigmoid: {do_sigmoid}", file=output)
    log(f"\tallow_prostt5: {allow_prostt5}", file=output)
    log(f"\tprostt5_dim: {prostt5_dim}", file=output)
    if allow_prostt5:
        log(f"\tEmbedding source: ProstT5 (projected from {args.prostt5_dim} -> {projection_dim})", file=output)
    else:
        log(f"\tEmbedding source: ESM2 (projected from {args.input_dim} -> {projection_dim})", file=output)
    model = ConfiguredModelInteraction(
        embedding_model,
        contact_model,
        use_cuda,
        dropout_p,
        grid_size=grid_size,
        classifier_d_model=classifier_d_model,
        contact_max_length=contact_max_length,
        map_out_channels=map_out_channels,
        do_w=do_w,
        pool_size=pool_width,
        do_pool=do_pool,
        do_sigmoid=do_sigmoid,
    )
    model.use_cuda = use_cuda

    log(model, file=output)
    _log_parameter_summary(model, output)

    if args.checkpoint is not None:
        log(
            f"Loading model from checkpoint {args.checkpoint}",
            file=output,
        )
        state_dict = torch.load(args.checkpoint)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError:
            log(
                "Warning: Loading model with strict=False due to mismatch in state_dict keys",
                file=output,
            )
            model.load_state_dict(state_dict, strict=False)

    if use_cuda:
        model.cuda()

    # Train the model
    lr = args.lr
    wd = args.weight_decay
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    save_prefix = args.save_prefix

    
    tok_params = []
    base_params = []
    scalar_params = []
    scalar_names = ()

    tok_names = (
        # Legacy token classifier names
        "map_proj",
        "map_encoder",
        # CLEAR classifier names
        "map_stage1",
        "g_inject",
        "map_stage2",
        # Shared heads
        "feat_proj",
        "clf_head",
    )
        
    for n, p in model.named_parameters():
        if any(k in n for k in scalar_names):
            scalar_params.append(p)
            log(f"  scalar  {n}  {tuple(p.shape)}", file=output)
        elif any(k in n for k in tok_names):
            tok_params.append(p)
            log(f"  tok     {n}  {tuple(p.shape)}", file=output)
        else:
            base_params.append(p)
            log(f"  base    {n}  {tuple(p.shape)}", file=output)

    base_optim = torch.optim.AdamW(
        [
            {"params": base_params,   "lr": lr,        "weight_decay": wd},
            {"params": tok_params,    "lr": lr * 0.3,  "weight_decay": wd * 2.0},
            {"params": scalar_params, "lr": lr * 2.0,  "weight_decay": 0.0},
        ],
        eps=1e-6,
        betas=(0.9, 0.999),
    )


    optimizer = (
        optim.Lookahead(base_optim, k=5, alpha=0.5)
        if getattr(args, "use_lookahead", False)
        else base_optim
    )


    lr_manager = LRRestarter(
        base_optim,
        initial_T_max=8,  # full cycle initially
        restart_T_max=8,  # shorter cycles after restarts
        patience=4,  # wait 3 epochs of no improvement
        start_restart_epoch=8,  # don't restart before epoch 8
    )
    

        
    log(f'Using save prefix "{save_prefix}"', file=output)
    log(f"Training with Adam: lr={lr}, weight_decay={wd}", file=output)
    log(f"\tuse_lookahead: {getattr(args, 'use_lookahead', False)}", file=output)
    log(f"\tsymmetry_lambda: {args.symmetry_lambda}", file=output)
    log(f"\tnum_epochs: {num_epochs}", file=output)
    log(f"\tbatch_size: {batch_size}", file=output)
    output.flush()

    batch_report_fmt = "[{}/{}] training {:.1%}: Loss={:.6}, Accuracy={:.3%}, MSE={:.6}"
    epoch_report_fmt = "Finished Epoch {}/{}: Loss={:.6}, Accuracy={:.3%}, MSE={:.6}, Precision={:.6}, Recall={:.6}, F1={:.6}, AUPR={:.6}"
    
    
    best_aupr = float("-inf")
    best_epoch = -1
    patience = 8
    min_delta = 1e-4
    bad_epochs = 0

    best_model_path = None
    if save_prefix is not None:
        best_model_path = save_prefix + "_best_model.sav"
    else:
        best_model_path = "best_model.sav"
       
    N = len(train_iterator) * batch_size
    global_step = 0
    steps_per_epoch = len(train_iterator)
    training_objective = InterfaceObjective(args)
    for epoch in range(num_epochs):
        if hasattr(training_objective, "set_epoch"):
            training_objective.set_epoch(epoch)
        epoch_start_time = time.perf_counter()
        model.train()

        n = 0
        loss_accum = 0
        acc_accum = 0
        mse_accum = 0
        loss_term_accums = {}
        
       
        # Train batches
        for batch_idx, (z0, z1, y) in enumerate(train_iterator):
            optimizer.zero_grad(set_to_none=True)
            loss, correct, mse, b, logits_used, loss_terms = training_objective(
                model,
                z0,
                z1,
                y,
                embeddings,
                run_tt=run_tt,
                glider_weight=glider_weight,
                glider_map=glider_map,
                glider_mat=glider_mat,
                use_cuda=use_cuda,
                structural_context=foldseek3dicontext,
                symmetry_lambda=args.symmetry_lambda,
            )
            loss.backward()

            loss_val = float(loss.detach().item())
            n += b
            loss_accum += b * (loss_val  - loss_accum) / n                
            acc_accum  += (correct - b * acc_accum) / n                 
            mse_accum  += b * (mse       - mse_accum)  / n
            for name, value in loss_terms.items():
                previous = loss_term_accums.get(name, 0.0)
                loss_term_accums[name] = previous + b * (value - previous) / n
            
            report = (n - b) // 100 < n // 100


            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.clip()
           
            global_step += 1

            if report:
                named_params = list(model.named_parameters())
                total_norm = _grad_l2_norm([p for _, p in named_params])
                grad_map_stage1 = _module_grad_norm(named_params, "clf.map_stage1")
                grad_g_inject = _module_grad_norm(named_params, "clf.g_inject")
                grad_map_stage2 = _module_grad_norm(named_params, "clf.map_stage2")
                grad_feat_proj = _module_grad_norm(named_params, "clf.feat_proj")
                grad_original_proj = _module_grad_norm(
                    named_params, "clf.original_feature_proj"
                )
                grad_transformer = _module_grad_norm(named_params, "clf.transformer")
                grad_map_token_proj = _module_grad_norm(
                    named_params, "clf.map_token_proj"
                )
                grad_interface_logit = _module_grad_norm(
                    named_params, "clf.interface_logit_head"
                )
                head_pattern = (
                    (
                        "clf.interaction_head",
                        "clf.interaction_residual",
                        "clf.logit_head",
                    )
                    if hasattr(model.clf, "interaction_head")
                    else (
                        "clf.logit_mlp"
                        if hasattr(model.clf, "logit_mlp")
                        else "clf.clf_head"
                    )
                )
                grad_clf_head = _module_grad_norm(named_params, head_pattern)

                tokens = [
                    epoch + 1,
                    num_epochs,
                    n / N,
                    loss_accum,
                    acc_accum,
                    mse_accum,
                ]
                log(batch_report_fmt.format(*tokens), file=output)
                train_terms = [
                    *(f"{name}={value:.6f}" for name, value in loss_term_accums.items()),
                    f"gnorm={total_norm:.4f}",
                    f"map1={grad_map_stage1:.4f}",
                    f"ginj={grad_g_inject:.4f}",
                    f"map2={grad_map_stage2:.4f}",
                    f"fproj={grad_feat_proj:.4f}",
                    f"origproj={grad_original_proj:.4f}",
                    f"trans={grad_transformer:.4f}",
                    f"maptok={grad_map_token_proj:.4f}",
                    f"iauxhead={grad_interface_logit:.4f}",
                    f"head={grad_clf_head:.4f}",
                    f"lr_base={base_optim.param_groups[0]['lr']:.2e}",
                    f"lr_tok={base_optim.param_groups[1]['lr']:.2e}",
                ]
                log("train terms: " + " ".join(train_terms), file=output)

                if args.log_wandb:
                    run.log(
                        {
                            "train/loss": loss_accum,
                            "train/accuracy": acc_accum,
                            "train/mse": mse_accum,
                            **{
                                f"train/{name}": value
                                for name, value in loss_term_accums.items()
                            },
                            "train/grad_norm": total_norm,
                            "train/grad_norm_map_stage1": grad_map_stage1,
                            "train/grad_norm_g_inject": grad_g_inject,
                            "train/grad_norm_map_stage2": grad_map_stage2,
                            "train/grad_norm_feat_proj": grad_feat_proj,
                            "train/grad_norm_original_feature_proj": grad_original_proj,
                            "train/grad_norm_transformer": grad_transformer,
                            "train/grad_norm_map_token_proj": grad_map_token_proj,
                            "train/grad_norm_interface_logit_head": grad_interface_logit,
                            "train/grad_norm_clf_head": grad_clf_head,
                            "train/lr_base": base_optim.param_groups[0]["lr"],
                            "train/lr_tok": base_optim.param_groups[1]["lr"],
                        }
                    )

                output.flush()

        model.eval()
        lr_now = base_optim.param_groups[0]["lr"]   # ← check base_optim, not optimizer
        lr_tok = base_optim.param_groups[1]["lr"]
        lr_scalar = base_optim.param_groups[2]["lr"]
        log(
            f"Epoch {epoch+1}: lr_base={lr_now:.3e} lr_tok={lr_tok:.3e} lr_scalar={lr_scalar:.3e}",
            file=output,
        )
        epoch_terms = [
            f"{name}={value:.6f}" for name, value in loss_term_accums.items()
        ]
        log("Epoch train terms: " + " ".join(epoch_terms), file=output)

        _sync_cuda(use_cuda)
        inference_start_time = time.perf_counter()
        with torch.no_grad():
       
            
            (
                inter_loss,
                inter_correct,
                inter_mse,
                inter_pr,
                inter_re,
                inter_f1,
                inter_aupr,
            ) = interaction_eval(
                model, test_iterator, embeddings, use_cuda, foldseek3dicontext
            )
        _sync_cuda(use_cuda)
        inference_time = time.perf_counter() - inference_start_time
        total_inference_time += inference_time
            
        lr_manager.step()
        lr_manager.update(inter_aupr, epoch)  
        
        with torch.no_grad():  
            
            tokens = [
                epoch + 1,
                num_epochs,
                inter_loss,
                inter_correct / test_size,
                inter_mse,
                inter_pr,
                inter_re,
                inter_f1,
                inter_aupr,
            ]
            log(epoch_report_fmt.format(*tokens), file=output)
            epoch_runtime = time.perf_counter() - epoch_start_time
            log(
                f"Epoch {epoch+1} timing: runtime={_format_duration(epoch_runtime)}, inference={_format_duration(inference_time)}",
                file=output,
            )

            if args.log_wandb:
                run.log(
                    {
                        "val/loss": inter_loss,
                        "val/accuracy": inter_correct / test_size,
                        "val/mse": inter_mse,
                        "val/precision": inter_pr,
                        "val/recall": inter_re,
                        "val/f1": inter_f1,
                        "val/aupr": inter_aupr,
                    }
                )

            # ---- Early stopping on val AUPR (save only best)
            val_aupr = float(
                inter_aupr.item() if hasattr(inter_aupr, "item") else inter_aupr
            )

            val_aupr = float(inter_aupr.item() if hasattr(inter_aupr, "item") else inter_aupr)

            if val_aupr > best_aupr + min_delta:
                best_aupr = val_aupr
                best_epoch = epoch + 1
                bad_epochs = 0

                
                torch.save(model, best_model_path)
                log(f"[BEST] epoch {best_epoch}: val AUPR={best_aupr:.6f} -> saved {best_model_path}", file=output)
            else:
                bad_epochs += 1
                log(f"[BEST] no improvement (best epoch {best_epoch}, AUPR={best_aupr:.6f}) bad_epochs={bad_epochs}/{patience}", file=output)

            output.flush()

            if bad_epochs >= patience:
                log(f"[EarlyStop] stop at epoch {epoch+1}. best epoch {best_epoch}, best AUPR={best_aupr:.6f}", file=output)
                break

    total_runtime = time.perf_counter() - overall_start_time
    log(
        f"Training summary timing: runtime={_format_duration(total_runtime)}, total_inference={_format_duration(total_inference_time)}",
        file=output,
    )

    if args.log_wandb:
        if save_prefix is not None and os.path.isfile(best_model_path):
            artifact = wandb.Artifact(
                name="trained-model",
                type="model",
                description="D-SCRIPT trained interaction model",
            )
            artifact.add_file(best_model_path)
            run.log_artifact(artifact)
        run.finish()


def _run_training(args):
    """
    Run training from arguments.

    :meta private:
    """

    output = args.outfile
    if output is None:
        output = sys.stdout
    else:
        output = open(output, "w")

    log(f"D-SCRIPT Version {__version__}", file=output, print_also=True)
    log(f"Called as: {' '.join(sys.argv)}", file=output, print_also=True)

    # Set the device
    device = args.device
    use_cuda = (device > -1) and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(device)
        log(
            f"Using CUDA device {device} - {torch.cuda.get_device_name(device)}",
            file=output,
            print_also=True,
        )
    else:
        log("Using CPU", file=output, print_also=True)
        device = "cpu"

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    train_model(args, output)

    output.close()


def main(args):
    global _POOLED_STORE
    _POOLED_STORE = PooledEmbeddingStore(args.pooled_cache)
    _MODEL_CONFIG["pooled_dim"] = args.pooled_dim
    _MODEL_CONFIG["pooled_modalities"] = tuple(
        m.strip() for m in args.pooled_modalities.split(",") if m.strip()
    )
    _MODEL_CONFIG["global_fusion"] = args.global_fusion
    if args.interface_diversity_lambda < 0:
        raise ValueError("--interface-diversity-lambda must be non-negative")
    if args.interface_logit_lambda < 0:
        raise ValueError("--interface-logit-lambda must be non-negative")
    if args.interface_separation_lambda < 0:
        raise ValueError("--interface-separation-lambda must be non-negative")
    if args.map_noise_std < 0:
        raise ValueError("--map-noise-std must be non-negative")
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
        interface_residue_position_encoding=args.interface_residue_position_encoding,
        interface_positive_hard_topk=args.interface_positive_hard_topk,
        interface_negative_hard_topk=args.interface_negative_hard_topk,
        interface_attention_temperature=args.interface_attention_temperature,
        interface_latent_dim=args.interface_latent_dim,
        interface_map_token_grid=args.interface_map_token_grid,
    )
    for pairs_path in (args.train, args.test):
        pairs = pd.read_csv(pairs_path, sep="\t", header=None)
        _POOLED_STORE.validate_ids(set(pairs.iloc[:, 0]) | set(pairs.iloc[:, 1]))
    _run_training(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    main(parser.parse_args())
