"""Independent ESM2/ProtT5/Raygun interface model with pooled feature maps."""

from __future__ import annotations

import torch

from .residue_position import add_residue_position
from .map_patch_mask import FILL_MODES, keep_topk_patches
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass

# Frozen per-protein vectors fused alongside the trainable ESM2 residue path.
POOLED_MODALITY_DIMS = {"prot": 1024, "ray": 1280}


@dataclass
class InteractionInputs:
    z0: torch.Tensor
    z1: torch.Tensor
    pooled0: dict | None = None
    pooled1: dict | None = None

    f0: torch.Tensor = None
    f1: torch.Tensor = None

    b0: torch.Tensor = None
    b1: torch.Tensor = None

    embed_foldseek: bool = False
    embed_backbone: bool = False

    def __post_init__(self):
        if self.embed_foldseek:
            assert self.f0 is not None and self.f1 is not None
            assert isinstance(self.f0, torch.Tensor) and isinstance(
                self.f1, torch.Tensor
            )
            assert (
                self.z0.get_device() == self.f0.get_device()
                and self.z0.get_device() == self.f1.get_device()
            )
            assert (
                self.f0.shape[1] == self.z0.shape[1]
                and self.f1.shape[1] == self.z1.shape[1]
            )
        if self.embed_backbone:
            assert self.b0 is not None and self.b1 is not None
            assert isinstance(self.b0, torch.Tensor) and isinstance(
                self.b1, torch.Tensor
            )
            assert (
                self.z0.get_device() == self.b0.get_device()
                and self.z0.get_device() == self.b1.get_device()
            )
            assert (
                self.b0.shape[1] == self.z0.shape[1]
                and self.b1.shape[1] == self.z1.shape[1]
            )

class LogisticActivation(nn.Module):
    """
    Implementation of Generalized Sigmoid
    Applies the element-wise function:

    :math:`\\sigma(x) = \\frac{1}{1 + \\exp(-k(x-x_0))}`

    :param x0: The value of the sigmoid midpoint
    :type x0: float
    :param k: The slope of the sigmoid - trainable -  :math:`k \\geq 0`
    :type k: float
    :param train: Whether :math:`k` is a trainable parameter
    :type train: bool
    """

    def __init__(self, x0=0, k=1, train=False):
        super().__init__()
        self.x0 = x0
        self.k = nn.Parameter(torch.FloatTensor([float(k)]))
        self.k.requires_grad = train

    def forward(self, x):
        """
        Applies the function to the input elementwise

        :param x: :math:`(N \\times *)` where :math:`*` means, any number of additional dimensions
        :type x: torch.Tensor
        :return: :math:`(N \\times *)`, same shape as the input
        :rtype: torch.Tensor
        """
        o = torch.clamp(1 / (1 + torch.exp(-self.k * (x - self.x0))), min=0, max=1)
        return o

    def clip(self):
        """
        Restricts sigmoid slope :math:`k` to be greater than or equal to 0, if :math:`k` is trained.

        :meta private:
        """
        self.k.data.clamp_(min=0)

class ResBlock(nn.Module):
    def __init__(self, d: int, p_drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(p_drop),
        )
    def forward(self, x): return x + self.net(x)

class ResidualFFN(nn.Module):
    def __init__(self, d: int, p_drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(4 * d, d),
            nn.Dropout(p_drop),
        )

    def forward(self, x):
        return self.net(x)

class PairClassifierTokens(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        grid: int = 16,
        p_drop: float = 0.5,
        use_input_norm: bool = True,
        clamp_in: float | None = 5.0,
        g_fused_dim: int = 256,
        map_in_channels: int = 8,
        map_noise_std: float = 0.0,
        use_map_stage2: bool = True,
    ):
        super().__init__()
        self.use_input_norm      = bool(use_input_norm)
        self.clamp_in            = clamp_in
        self.grid                = int(grid)
        if map_noise_std < 0:
            raise ValueError("map_noise_std must be non-negative")
        self.map_noise_std      = float(map_noise_std)
        self.use_map_stage2 = bool(use_map_stage2)

        seq_dim  = d_model * 2
        proj_dim = g_fused_dim
        cond_hid = max(64, g_fused_dim // 2)

        self.map_in_channels = int(map_in_channels)
        self.in_norm = nn.GroupNorm(
            self.map_in_channels, self.map_in_channels, eps=1e-6, affine=True
        )
        self.map_global_channels = 8

        self.map_stage1 = nn.Sequential(
            nn.Conv2d(self.map_in_channels + self.map_global_channels, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.map_skip = nn.Conv2d(
            self.map_in_channels + self.map_global_channels, d_model, kernel_size=1, bias=False
        )

        self.map_g_proj = nn.Sequential(
            nn.Linear(g_fused_dim, cond_hid),
            nn.GELU(),
            nn.LayerNorm(cond_hid),
            nn.Linear(cond_hid, self.map_global_channels),
        )

        self.g_inject = nn.Sequential(
            nn.Linear(g_fused_dim, cond_hid),
            nn.GELU(),
            nn.LayerNorm(cond_hid),
            nn.Linear(cond_hid, d_model),
        )

        self.map_stage2 = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )

        # feat_proj tied to g_fused_dim
        self.feat_proj = nn.Linear(seq_dim, proj_dim)

        # clf_head with residual block
        clf_in = seq_dim + proj_dim * 3
        self.clf_head = nn.Sequential(
            nn.Linear(clf_in, d_model * 4),
            nn.LayerNorm(d_model * 4),
            nn.GELU(),
            nn.Dropout(p_drop),
            ResBlock(d_model * 4, p_drop),
            nn.Linear(d_model * 4, 1),
        )
        nn.init.normal_(self.clf_head[-1].weight, std=0.01)
        nn.init.constant_(self.clf_head[-1].bias, 0.0)
        nn.init.zeros_(self.map_g_proj[-1].weight)
        nn.init.zeros_(self.map_g_proj[-1].bias)
        nn.init.zeros_(self.map_skip.weight)

    # -------------------------------------------------------------------------

    def _apply_1d_rope(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        dim = x.shape[-1]
        if dim % 2 != 0:
            raise ValueError(f"RoPE expects an even feature dim, got {dim}")

        half_dim = dim // 2
        freq_seq = torch.arange(half_dim, device=x.device, dtype=torch.float32)
        inv_freq = 10000.0 ** (-2.0 * freq_seq / dim)
        angles = coords.to(dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
        sin = angles.sin().unsqueeze(0).to(dtype=x.dtype)
        cos = angles.cos().unsqueeze(0).to(dtype=x.dtype)

        x_pair = x.reshape(*x.shape[:-1], half_dim, 2)
        x0 = x_pair[..., 0]
        x1 = x_pair[..., 1]

        out = torch.empty_like(x_pair)
        out[..., 0] = x0 * cos - x1 * sin
        out[..., 1] = x0 * sin + x1 * cos
        return out.flatten(start_dim=-2)

    def _apply_grid_rope(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        _, T, D = tokens.shape
        if T != height * width:
            raise ValueError(f"Expected T==height*width, got T={T}, H={height}, W={width}")

        row_dim = D // 2
        col_dim = D - row_dim
        row_dim -= row_dim % 2
        col_dim -= col_dim % 2
        rope_dim = row_dim + col_dim

        rows = torch.arange(height, device=tokens.device).repeat_interleave(width)
        cols = torch.arange(width, device=tokens.device).repeat(height)

        rope_parts = []
        if row_dim > 0:
            rope_parts.append(self._apply_1d_rope(tokens[..., :row_dim], rows))
        if col_dim > 0:
            start = row_dim
            rope_parts.append(self._apply_1d_rope(tokens[..., start:start + col_dim], cols))
        if rope_dim < D:
            rope_parts.append(tokens[..., rope_dim:])

        return torch.cat(rope_parts, dim=-1)
    # -------------------------------------------------------------------------

    def _extract_map_summary(self, map_input: torch.Tensor, g_fused: torch.Tensor):
        g = self.grid
        B = map_input.shape[0]
        x_pool = F.adaptive_avg_pool2d(map_input, (g, g))
        g_map = self.map_g_proj(g_fused)[:, :, None, None].expand(
            B, self.map_global_channels, g, g
        )
        g_scale = 0.1
        x_pool = torch.cat([x_pool, g_scale * g_map], dim=1)        # [B, 1+K, g, g]
        map_feat = self.map_stage1(x_pool)                          # [B, D, g, g]
        map_feat = map_feat + self.map_skip(x_pool)                 # [B, D, g, g]

        B, D, _, _ = map_feat.shape
        tokens = map_feat.flatten(2).transpose(1, 2)                # [B, g*g, D]
        tokens = self._apply_grid_rope(tokens, g, g)
        map_feat = tokens.transpose(1, 2).reshape(B, D, g, g)       # [B, D, g, g]

        g_ctx = self.g_inject(g_fused)[:, :, None, None]            # [B, D, 1, 1]
        map_feat = F.gelu(map_feat + g_ctx)
        if self.use_map_stage2:
            map_feat = map_feat + self.map_stage2(map_feat)         # [B, D, g, g]

        feat_avg = F.adaptive_avg_pool2d(map_feat, 1).flatten(1)    # [B, D]
        feat_max = F.adaptive_max_pool2d(map_feat, 1).flatten(1)    # [B, D]
        feat = torch.cat([feat_avg, feat_max], dim=1)               # [B, 2D]
        feat_proj = self.feat_proj(feat)                            # [B, proj_dim]
        return feat, feat_proj, map_feat

    def extract_feat(self, yhat: torch.Tensor, g_fused: torch.Tensor):
        x = self.in_norm(yhat) if self.use_input_norm else yhat
        if self.clamp_in is not None:
            x = x.clamp(-float(self.clamp_in), float(self.clamp_in))
        if self.training and self.map_noise_std > 0.0:
            x = x + self.map_noise_std * torch.randn_like(x)

        feat, feat_proj, stage_map = self._extract_map_summary(x, g_fused)

        assert feat_proj.shape == g_fused.shape, \
            f"feat_proj {feat_proj.shape} vs g_fused {g_fused.shape}"

        feat = torch.cat(
            [feat, g_fused, feat_proj + g_fused, feat_proj * g_fused], dim=1
        )

        return {
            "feat": feat,
            "stage_map": stage_map,
        }

    # -------------------------------------------------------------------------

    def classify_from_feat(self, feat: torch.Tensor) -> torch.Tensor:
        return self.clf_head(feat)

    def forward(self, yhat: torch.Tensor, g: torch.Tensor):
        aux = self.extract_feat(yhat, g)
        logits = self.classify_from_feat(aux["feat"])
        return logits, aux["feat"], aux["stage_map"]


class InterfaceLatentClassifier(nn.Module):
    """Turn pair features into interface tokens and fuse them with the source feature."""

    def __init__(
        self,
        feature_extractor: PairClassifierTokens,
        sequence_dim: int,
        d_model: int = 128,
        num_interface_tokens: int = 4,
        num_negative_interface_tokens: int | None = None,
        transformer_interface_mode: str = "negative",
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout: float = 0.1,
        hard_topk: int = 4,
        attention_temperature: float = 0.5,
        latent_dim: int = 64,
        map_token_grid: int = 4,
        map_keep_topk: int = 0,
        map_patch_grid: int = 16,
        map_patch_fill: str = "zero",
        positive_hard_topk: int | None = None,
        negative_hard_topk: int | None = None,
        residue_position_encoding: str = "none",
    ):
        super().__init__()
        if num_interface_tokens < 1:
            raise ValueError("num_interface_tokens must be positive")
        if num_negative_interface_tokens is None:
            num_negative_interface_tokens = num_interface_tokens
        if num_negative_interface_tokens < 1:
            raise ValueError("num_negative_interface_tokens must be positive")
        valid_interface_modes = {
            "positive",
            "positive_both_head",
            "negative",
            "negative_both_head",
            "both",
        }
        if transformer_interface_mode not in valid_interface_modes:
            raise ValueError(
                "transformer_interface_mode must be positive, "
                "positive_both_head, negative, negative_both_head, or both"
            )
        if transformer_layers < 1:
            raise ValueError("transformer_layers must be positive")
        if transformer_heads < 1 or d_model % transformer_heads:
            raise ValueError("transformer_heads must divide d_model")
        if hard_topk < 1:
            raise ValueError("hard_topk must be positive")
        if attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive")
        if map_token_grid < 1:
            raise ValueError("map_token_grid must be positive")

        self.feature_extractor = feature_extractor
        self.num_interface_tokens = int(num_interface_tokens)
        self.num_negative_interface_tokens = int(num_negative_interface_tokens)
        self.transformer_interface_mode = transformer_interface_mode
        self.d_model = int(d_model)
        self.hard_topk = int(hard_topk)
        self.positive_hard_topk = int(hard_topk if positive_hard_topk is None else positive_hard_topk)
        self.negative_hard_topk = int(hard_topk if negative_hard_topk is None else negative_hard_topk)
        if self.positive_hard_topk < 1 or self.negative_hard_topk < 1:
            raise ValueError("positive_hard_topk and negative_hard_topk must be positive")
        if residue_position_encoding not in {"none", "sinusoidal"}:
            raise ValueError("residue_position_encoding must be none or sinusoidal")
        self.residue_position_encoding = residue_position_encoding
        self.attention_temperature = float(attention_temperature)
        self.map_token_grid = int(map_token_grid)
        # Keep-top-k patch bottleneck on the FULL-RESOLUTION map; 0 = off and
        # bit-identical to every run before it. See dscript/models/map_patch_mask.py
        # for why patches are blocks of the full map rather than map tokens:
        # this head pools the map to map_token_grid**2 = 16 tokens by default,
        # so a token-level "keep 10" would retain 62% and bottleneck nothing.
        if int(map_keep_topk) < 0:
            raise ValueError("map_keep_topk must be non-negative (0 disables it)")
        if int(map_patch_grid) < 1:
            raise ValueError("map_patch_grid must be positive")
        if map_patch_fill not in FILL_MODES:
            raise ValueError(f"map_patch_fill must be one of {FILL_MODES}")
        self.map_keep_topk = int(map_keep_topk)
        self.map_patch_grid = int(map_patch_grid)
        self.map_patch_fill = str(map_patch_fill)
        # Retained as configuration metadata for checkpoint/run compatibility.
        # The joint residual head keeps its hidden representation at d_model
        # instead of forcing prediction through the former 64-D bottleneck.
        self.latent_dim = int(latent_dim)
        feature_dim = feature_extractor.clf_head[0].in_features
        self.feature_dim = feature_dim

        # The parent vector mixes pooled, additive, and multiplicative terms.
        # Normalize it once before feeding any of the interface branches.
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.original_feature_proj = nn.Sequential(
            nn.Linear(feature_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.interface_query = nn.Parameter(
            torch.empty(1, num_interface_tokens, d_model)
        )
        self.negative_interface_query = nn.Parameter(
            torch.empty(1, num_negative_interface_tokens, d_model)
        )
        self.sequence_proj = nn.Sequential(
            nn.Linear(sequence_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.interface_fusion = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.interface_token_norm = nn.LayerNorm(d_model)
        map_feature_dim = feature_extractor.map_stage1[0].out_channels
        self.map_token_proj = nn.Sequential(
            nn.Linear(map_feature_dim, d_model),
            nn.LayerNorm(d_model),
        )
        map_token_count = self.map_token_grid**2
        self.map_position = nn.Parameter(torch.empty(1, map_token_count, d_model))
        self.token_type = nn.Parameter(torch.empty(1, 3, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=transformer_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.interface_pool = nn.Linear(d_model, 1)
        self.map_pool = nn.Linear(d_model, 1)
        self.interface_logit_head = nn.Linear(d_model, 1)
        self.negative_interface_logit_head = nn.Linear(d_model, 1)
        interaction_feature_count = (
            5
            if transformer_interface_mode
            in {"positive_both_head", "negative_both_head", "both"}
            else 4
        )
        self.interaction_head = nn.Sequential(
            nn.Linear(interaction_feature_count * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.interaction_residual = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Non-linear prediction head on top of the residual pair latent.
        head_hidden = max(1, d_model // 2)
        self.logit_head = nn.Sequential(
            nn.Linear(d_model, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        nn.init.normal_(self.token_type, std=0.02)
        nn.init.normal_(self.map_position, std=0.02)
        nn.init.normal_(self.interface_query, std=0.02)
        nn.init.normal_(self.negative_interface_query, std=0.02)
        nn.init.zeros_(self.interface_logit_head.bias)
        nn.init.zeros_(self.negative_interface_logit_head.bias)
        nn.init.zeros_(self.logit_head[-1].bias)
        self.last_interface_attention = None
        self.last_negative_interface_attention = None
        self.last_interface_pool_weights = None
        self.last_negative_interface_pool_weights = None
        self.last_map_pool_weights = None
        self.last_interface_logit = None
        self.last_negative_interface_logit = None
        self.last_pair_latent = None

    def extract_feat(self, yhat: torch.Tensor, g_fused: torch.Tensor):
        return self.feature_extractor.extract_feat(yhat, g_fused)

    def _project_residues(self, sequence: torch.Tensor) -> torch.Tensor:
        return add_residue_position(
            self.sequence_proj(sequence),
            getattr(self, "residue_position_encoding", "none"),
        )

    def _attend_sequence(
        self, sequence: torch.Tensor, queries: torch.Tensor | None = None
    ):
        values = self._project_residues(sequence)
        return self._attend_values(values, queries)

    def _attend_values(
        self, values: torch.Tensor, queries: torch.Tensor | None = None
    ):
        #This function selects the top-k value vectors most relevant to each query and averages them. It uses hard selection during the forward pass and soft-attention gradients during backpropagation, returning the averaged vectors and attention weights.
        if queries is None:
            queries = self.interface_query
        # Resolve the query bank before expand creates a tensor view. Fall back
        # to the shared setting for full-model checkpoints predating bank settings.
        bank_setting = (
            "negative_hard_topk" if queries is self.negative_interface_query
            else "positive_hard_topk"
        )
        hard_topk = getattr(self, bank_setting, self.hard_topk)
        queries = queries.expand(values.shape[0], -1, -1)
        scores = torch.einsum("bkd,bld->bkl", queries, values)
        scores = scores / (self.d_model**0.5 * self.attention_temperature)
        soft_attention = torch.softmax(scores, dim=-1)
        selected_count = min(hard_topk, soft_attention.shape[-1])
        selected = soft_attention.topk(selected_count, dim=-1).indices
        hard_attention = torch.zeros_like(soft_attention).scatter_(-1, selected, 1.0)
        hard_attention = hard_attention / hard_attention.sum(dim=-1, keepdim=True)
        attention = hard_attention + soft_attention - soft_attention.detach()
        attended = torch.einsum("bkl,bld->bkd", attention, values)
        return attended, attention

    def classify_from_feat(
        self,
        feat: torch.Tensor,
        sequence0: torch.Tensor,
        sequence1: torch.Tensor,
        map_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = feat.shape[0]
        # Normalize the pair feature and build the global original token.
        feat = self.feature_norm(feat)
        original_feature = self.original_feature_proj(feat)
        original = original_feature.unsqueeze(1) + self.token_type[:, 0:1]

        # Convert the contact feature map into a grid of Transformer tokens.
        if map_features is None:
            map_tokens = original_feature.new_zeros(
                batch_size, self.map_token_grid**2, self.d_model
            )
        else:
            # Applied BEFORE the pooling, so the bottleneck is a property of the
            # map and not of the token grid. getattr defaults keep a whole-model
            # pickle written before this knob existed loadable, as with
            # mask_scope / mask_eval / pool_topk.
            if getattr(self, "map_keep_topk", 0) > 0:
                map_features = keep_topk_patches(
                    map_features,
                    getattr(self, "map_patch_grid", 16),
                    self.map_keep_topk,
                    getattr(self, "map_patch_fill", "zero"),
                )
            pooled_map = F.adaptive_avg_pool2d(
                map_features, (self.map_token_grid, self.map_token_grid)
            )
            map_tokens = self.map_token_proj(pooled_map.flatten(2).transpose(1, 2))

        map_tokens = map_tokens + self.map_position + self.token_type[:, 1:2]

        interface, negative_interface = self._interface_tokens(sequence0, sequence1)

        # Add token types and route the configured interface bank(s).
        interface = interface + self.token_type[:, 2:3]
        negative_interface = negative_interface + self.token_type[:, 2:3]

        if self.transformer_interface_mode in {"positive", "positive_both_head"}:
            transformer_interfaces = interface
        elif self.transformer_interface_mode in {
            "negative",
            "negative_both_head",
        }:
            transformer_interfaces = negative_interface
        else:
            transformer_interfaces = torch.cat(
                (interface, negative_interface), dim=1
            )
        return self._finish_classification(
            original, original_feature, map_tokens, interface,
            negative_interface, transformer_interfaces,
        )

    def _interface_tokens(self, sequence0: torch.Tensor, sequence1: torch.Tensor):
        """Return the positive and negative pair tokens, each [B, K, d_model].

        Subclasses override this to change how residues become pair tokens;
        must also set ``last_interface_attention`` and
        ``last_negative_interface_attention`` to ([B,K,N], [B,K,M]) pairs.
        """
        # Project residues, then summarize them with positive and negative
        # learned query banks.
        values0 = self._project_residues(sequence0)
        values1 = self._project_residues(sequence1)

        protein0, attention0 = self._attend_values(values0, self.interface_query)
        protein1, attention1 = self._attend_values(values1, self.interface_query)

        negative0, negative_attention0 = self._attend_values(
            values0, self.negative_interface_query
        )
        negative1, negative_attention1 = self._attend_values(
            values1, self.negative_interface_query
        )
        symmetric_pair = torch.cat(
            (
                protein0 + protein1,
                (protein0 - protein1).abs(),
                protein0 * protein1,
            ),
            dim=-1,
        )
        interface = self.interface_fusion(symmetric_pair)
        interface = self.interface_token_norm(interface + self.interface_query)
        negative_symmetric_pair = torch.cat(
            (
                negative0 + negative1,
                (negative0 - negative1).abs(),
                negative0 * negative1,
            ),
            dim=-1,
        )
        negative_interface = self.interface_fusion(negative_symmetric_pair)
        negative_interface = self.interface_token_norm(
            negative_interface + self.negative_interface_query
        )
        self.last_interface_attention = (attention0, attention1)
        self.last_negative_interface_attention = (
            negative_attention0,
            negative_attention1,
        )
        return interface, negative_interface

    def _finish_classification(
        self, original, original_feature, map_tokens, interface,
        negative_interface, transformer_interfaces,
    ):
        # Jointly contextualize the routed tokens with self-attention.
        tokens = torch.cat((original, map_tokens, transformer_interfaces), dim=1)
        encoded = self.transformer(tokens)

        # Token 0 is the contextualized original; the following slices are maps
        # and interface banks. Bypassed banks keep their pre-Transformer values.
        transformed_original = encoded[:, 0]
        map_end = 1 + self.map_token_grid**2
        map_latents = encoded[:, 1:map_end]

        if self.transformer_interface_mode in {"positive", "positive_both_head"}:
            interface_latents = encoded[:, map_end:]
            negative_interface_latents = negative_interface
        elif self.transformer_interface_mode in {
            "negative",
            "negative_both_head",
        }:
            interface_latents = interface
            negative_interface_latents = encoded[:, map_end:]
        else:
            interface_end = map_end + self.num_interface_tokens
            interface_latents = encoded[:, map_end:interface_end]
            negative_interface_latents = encoded[:, interface_end:]

        # Learned scalar attention scores reduce each token bank to one vector.
        map_pool_weights = torch.softmax(self.map_pool(map_latents), dim=1)
        pooled_map = (map_pool_weights * map_latents).sum(dim=1)

        pool_weights = torch.softmax(self.interface_pool(interface_latents), dim=1)
        pooled_interface = (pool_weights * interface_latents).sum(dim=1)

        negative_pool_weights = torch.softmax(
            self.interface_pool(negative_interface_latents), dim=1
        )
        pooled_negative_interface = (
            negative_pool_weights * negative_interface_latents
        ).sum(dim=1)

        self.last_interface_logit = self.interface_logit_head(pooled_interface)
        self.last_negative_interface_logit = self.negative_interface_logit_head(
            pooled_negative_interface
        )

        # The head sees the transformed pair token, the projected original
        # feature, and the pooled map/interface vectors.
        interface_features = (
            (pooled_interface, pooled_negative_interface)
            if self.transformer_interface_mode
            in {"positive_both_head", "negative_both_head", "both"}
            else (
                pooled_interface
                if self.transformer_interface_mode == "positive"
                else pooled_negative_interface,
            )
        )
        head_features = torch.cat(
            (transformed_original, original_feature, pooled_map, *interface_features),
            dim=-1,
        )
        latent = self.interaction_head(head_features)
        latent = latent + self.interaction_residual(latent)
        self.last_interface_pool_weights = pool_weights.squeeze(-1)
        self.last_negative_interface_pool_weights = negative_pool_weights.squeeze(
            -1
        )
        self.last_map_pool_weights = map_pool_weights.squeeze(-1)
        self.last_pair_latent = latent
        return self.logit_head(latent)

    def forward(
        self,
        yhat: torch.Tensor,
        g_fused: torch.Tensor,
        sequence0: torch.Tensor,
        sequence1: torch.Tensor,
    ):
        aux = self.extract_feat(yhat, g_fused)
        logit = self.classify_from_feat(
            aux["feat"], sequence0, sequence1, aux["stage_map"]
        )
        return logit, self.last_pair_latent, aux["stage_map"]


class ModelInteraction(nn.Module):
    classifier_cls = InterfaceLatentClassifier

    def __init__(
        self,
        *args,
        pooled_dim: int = 32,
        pooled_modalities: tuple[str, ...] = ("prot", "ray"),
        global_fusion: str = "concat",
        interface_d_model: int = 128,
        num_interface_tokens: int = 4,
        num_negative_interface_tokens: int | None = None,
        interface_transformer_mode: str = "negative",
        interface_transformer_layers: int = 2,
        interface_transformer_heads: int = 4,
        interface_transformer_dropout: float | None = None,
        interface_hard_topk: int = 4,
        interface_positive_hard_topk: int | None = None,
        interface_negative_hard_topk: int | None = None,
        interface_residue_position_encoding: str = "none",
        interface_attention_temperature: float = 0.5,
        interface_latent_dim: int = 64,
        interface_map_token_grid: int = 4,
        interface_map_keep_topk: int = 0,
        interface_map_patch_grid: int = 16,
        interface_map_patch_fill: str = "zero",
        **kwargs,
    ):
        dropout = float(args[3] if len(args) > 3 else kwargs.get("dropout", 0.2))
        # Interface tokens use the first map stage directly.
        kwargs["use_map_stage2"] = False
        if pooled_dim < 2:
            raise ValueError("pooled_dim must be at least 2")
        self.pooled_dim = pooled_dim
        # Empty modalities give the ESM2-only baseline; order is fixed for reproducible layouts.
        unknown = set(pooled_modalities) - set(POOLED_MODALITY_DIMS)
        if unknown:
            raise ValueError(f"Unknown pooled modalities: {sorted(unknown)}")
        self.pooled_modalities = tuple(m for m in POOLED_MODALITY_DIMS if m in pooled_modalities)
        if global_fusion not in ("sum", "concat"):
            raise ValueError("global_fusion must be 'sum' or 'concat'")
        self.global_fusion = global_fusion
        self._init_backbone(*args, **kwargs)
        # ESM2 enters through the residue path in cpred; pooled modalities add map channels.
        self.pooled_projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(POOLED_MODALITY_DIMS[name], pooled_dim), nn.LayerNorm(pooled_dim), nn.Tanh()
            )
            for name in self.pooled_modalities
        })
        # Lift pooled features to the BiLSTM global dim so modalities share one interaction space.
        global_dim = 2 * self.seq_bilstm.hidden_size
        self.pooled_to_global = nn.ModuleDict({
            name: nn.Linear(pooled_dim, global_dim) for name in self.pooled_projections
        })
        if interface_transformer_dropout is None:
            interface_transformer_dropout = dropout
        # Subclasses may swap the classifier class and add constructor kwargs.
        self.clf = self.classifier_cls(
            self.clf,
            sequence_dim=2 * self.seq_bilstm.hidden_size,
            d_model=interface_d_model,
            num_interface_tokens=num_interface_tokens,
            num_negative_interface_tokens=num_negative_interface_tokens,
            transformer_interface_mode=interface_transformer_mode,
            transformer_layers=interface_transformer_layers,
            transformer_heads=interface_transformer_heads,
            dropout=float(interface_transformer_dropout),
            hard_topk=interface_hard_topk,
            positive_hard_topk=interface_positive_hard_topk,
            negative_hard_topk=interface_negative_hard_topk,
            residue_position_encoding=interface_residue_position_encoding,
            attention_temperature=interface_attention_temperature,
            latent_dim=interface_latent_dim,
            map_token_grid=interface_map_token_grid,
            map_keep_topk=interface_map_keep_topk,
            map_patch_grid=interface_map_patch_grid,
            map_patch_fill=interface_map_patch_fill,
            **getattr(self, "_extra_classifier_kwargs", {}),
        )
        self._interface_diversity_terms = []
        self._interface_separation_terms = []
        self._interface_aux_logits = []

    def _map_predict_one_direction(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], InteractionInputs):
            inputs = args[0]
        elif len(args) >= 2:
            inputs = self._build_interaction_inputs(*args, **kwargs)
        else:
            raise TypeError("expected InteractionInputs or z0 and z1")

        C, g_add, g_mul, int_abs, sequence0, sequence1 = self.cpred(
            inputs, return_sequence_embeddings=True
        )
        if self.training and not hasattr(self, "_printed_batch_B"):
            self._printed_batch_B = True
            print("[DEBUG map_predict] C shape =", tuple(C.shape))

        if self.do_w:
            height, width = C.shape[-2:]
            rows = torch.arange(height, device=C.device, dtype=C.dtype)
            cols = torch.arange(width, device=C.device, dtype=C.dtype)
            row_weight = torch.exp(
                self.lambda_
                * -torch.square((rows + 1 - ((height + 1) / 2)) / (-((height + 1) / 2)))
            )
            col_weight = torch.exp(
                self.lambda_
                * -torch.square((cols + 1 - ((width + 1) / 2)) / (-((width + 1) / 2)))
            )
            weight = row_weight.unsqueeze(1) * col_weight
            yhat = C * ((1 - self.theta) * weight + self.theta)
        else:
            yhat = C

        if self.pooled_modalities and (inputs.pooled0 is None or inputs.pooled1 is None):
            raise ValueError(
                f"Per-protein pooled embeddings are required for {list(self.pooled_modalities)}"
            )
        pooled_maps = []
        # Symmetric (add, mul, abs) pair terms per modality; ESM2 comes from the BiLSTM pooling.
        pair_terms = [(g_add, g_mul, int_abs)]
        # ESM2 channels retain residue-map information. New axes are learned features.
        grid = self.clf.feature_extractor.grid
        yhat = F.adaptive_avg_pool2d(yhat, (grid, grid))
        for name, projection in self.pooled_projections.items():
            a = projection(inputs.pooled0[name].to(device=yhat.device, dtype=yhat.dtype))
            b = projection(inputs.pooled1[name].to(device=yhat.device, dtype=yhat.dtype))
            outer = a.unsqueeze(-1) * b.unsqueeze(-2)
            pooled_maps.append(F.adaptive_avg_pool2d(outer.unsqueeze(1), (grid, grid)))
            a, b = self.pooled_to_global[name](a), self.pooled_to_global[name](b)
            pair_terms.append((a + b, a * b, (a - b).abs()))
        yhat = torch.cat((yhat, *pooled_maps), dim=1)
        if self.global_fusion == "sum":
            global_feature = torch.cat([sum(terms) for terms in zip(*pair_terms)], dim=1)
        else:
            global_feature = torch.cat([t for terms in pair_terms for t in terms], dim=1)
        logit, feat, stage_map = self.clf(yhat, global_feature, sequence0, sequence1)
        return stage_map, logit, feat

    @staticmethod
    def _attention_overlap(attention: torch.Tensor) -> torch.Tensor:
        """Mean off-diagonal cosine overlap between spatial token maps."""
        token_count = attention.shape[1]
        if token_count < 2:
            return attention.new_zeros(())
        flat = F.normalize(attention.flatten(2), dim=-1)
        similarities = flat @ flat.transpose(1, 2)
        off_diagonal = ~torch.eye(
            token_count, dtype=torch.bool, device=attention.device
        )
        return similarities.masked_select(off_diagonal.unsqueeze(0)).mean()

    def clear_interface_diversity_terms(self):
        self._interface_diversity_terms.clear()

    def pop_interface_diversity_loss(self):
        if not self._interface_diversity_terms:
            return next(self.parameters()).new_zeros(())
        loss = torch.stack(self._interface_diversity_terms).mean()
        self._interface_diversity_terms.clear()
        return loss

    def clear_interface_separation_terms(self):
        self._interface_separation_terms.clear()

    def pop_interface_separation_loss(self):
        if not self._interface_separation_terms:
            return next(self.parameters()).new_zeros(())
        loss = torch.stack(self._interface_separation_terms).mean()
        self._interface_separation_terms.clear()
        return loss

    def clear_interface_aux_logits(self):
        self._interface_aux_logits.clear()

    def pop_interface_aux_logits(self):
        if not self._interface_aux_logits:
            return None
        positive12, negative12, positive21, negative21 = zip(
            *self._interface_aux_logits
        )
        self._interface_aux_logits.clear()
        return tuple(
            torch.cat(logits, dim=0)
            for logits in (positive12, negative12, positive21, negative21)
        )

    def map_predict_directions(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], InteractionInputs):
            inputs = args[0]
        elif len(args) >= 2:
            inputs = self._build_interaction_inputs(*args, **kwargs)
        else:
            raise TypeError("expected InteractionInputs or z0 and z1")

        forward = self._map_predict_one_direction(inputs)
        attention12 = self.clf.last_interface_attention
        negative_attention12 = self.clf.last_negative_interface_attention
        interface_logits12 = (
            self.clf.last_interface_logit,
            self.clf.last_negative_interface_logit,
        )
        reverse = self._map_predict_one_direction(self._reverse_inputs(inputs))
        attention21 = self.clf.last_interface_attention
        negative_attention21 = self.clf.last_negative_interface_attention
        interface_logits21 = (
            self.clf.last_interface_logit,
            self.clf.last_negative_interface_logit,
        )
        if self.training:
            self._interface_aux_logits.append(
                tuple(
                    logit.reshape(-1)
                    for logit in (*interface_logits12, *interface_logits21)
                )
            )
        if self.training and all(
            attention is not None
            for attention in (
                attention12,
                attention21,
                negative_attention12,
                negative_attention21,
            )
        ):
            directional_attentions = (
                *attention12,
                *attention21,
                *negative_attention12,
                *negative_attention21,
            )
            self._interface_diversity_terms.append(
                torch.stack(
                    [self._attention_overlap(a) for a in directional_attentions]
                ).mean()
            )
            self._interface_separation_terms.append(
                torch.stack(
                    [
                        F.cosine_similarity(
                            positive.flatten(2).unsqueeze(2),
                            negative.flatten(2).unsqueeze(1),
                            dim=-1,
                        ).mean()
                        for positive, negative in zip(
                            (*attention12, *attention21),
                            (*negative_attention12, *negative_attention21),
                        )
                    ]
                ).mean()
            )
        return forward, reverse

    def explain_interface(self, inputs: InteractionInputs):
        """Return directional and aligned interface-location distributions."""
        forward = self._map_predict_one_direction(inputs)
        attention12 = self.clf.last_interface_attention
        negative_attention12 = self.clf.last_negative_interface_attention
        reverse = self._map_predict_one_direction(self._reverse_inputs(inputs))
        attention21 = self.clf.last_interface_attention
        negative_attention21 = self.clf.last_negative_interface_attention
        if any(
            attention is None
            for attention in (
                attention12,
                attention21,
                negative_attention12,
                negative_attention21,
            )
        ):
            raise RuntimeError("interface attention was not produced")
        attention0, attention1 = attention12
        reverse_attention1, reverse_attention0 = attention21
        aligned0 = 0.5 * (attention0 + reverse_attention0)
        aligned1 = 0.5 * (attention1 + reverse_attention1)
        negative0, negative1 = negative_attention12
        reverse_negative1, reverse_negative0 = negative_attention21
        aligned_negative0 = 0.5 * (negative0 + reverse_negative0)
        aligned_negative1 = 0.5 * (negative1 + reverse_negative1)
        logit = 0.5 * (forward[1] + reverse[1])
        return {
            "logit": logit,
            "protein0_attention": aligned0,
            "protein1_attention": aligned1,
            "positive_protein0_attention": aligned0,
            "positive_protein1_attention": aligned1,
            "negative_protein0_attention": aligned_negative0,
            "negative_protein1_attention": aligned_negative1,
            "forward_attention": attention12,
            "reverse_attention": attention21,
            "negative_forward_attention": negative_attention12,
            "negative_reverse_attention": negative_attention21,
        }

    def _init_backbone(
        self,
        embedding,
        contact,
        use_cuda,
        dropout,
        grid_size=100,
        classifier_d_model=64,
        contact_max_length=512,
        map_out_channels=8,
        map_noise_std=0.0,
        use_map_stage2=True,
        do_w=True,
        # language_mod_size=25,
        do_sigmoid=True,
        do_pool=False,
        pool_size=9,
        theta_init=1,
        lambda_init=0,
        gamma_init=0,
    ):
        """
        Main D-SCRIPT model. Contains an embedding and contact model and offers access to those models. Computes pooling operations on contact map to generate interaction probability.

        :param embedding: Embedding model
        :type embedding: dscript.models.embedding.FullyConnectedEmbed
        :param contact: Contact model
        :type contact: dscript.models.contact_torch.ContactCNN
        :param use_cuda: Whether the model should be run on GPU
        :type use_cuda: bool
        :param do_w: whether to use the weighting matrix [default: True]
        :type do_w: bool
        :param classifier_d_model: hidden width for PairClassifierTokens [default: 64]
        :type classifier_d_model: int
        :param do_sigmoid: whether to use a final sigmoid activation [default: True]
        :type do_sigmoid: bool
        :param do_pool: whether to do a local max-pool prior to the global pool
        :type do_pool: bool
        :param pool_size: width of max-pool [default 9]
        :type pool_size: bool
        :param theta_init: initialization value of :math:`\\theta` for weight matrix [default: 1]
        :type theta_init: float
        :param lambda_init: initialization value of :math:`\\lambda` for weight matrix [default: 0]
        :type lambda_init: float
        :param gamma_init: initialization value of :math:`\\gamma` for global pooling [default: 0]
        :type gamma_init: float
        """
        super().__init__()
        self.use_cuda = use_cuda
        self.do_w = do_w
        self.do_sigmoid = do_sigmoid
        self.classifier_d_model = classifier_d_model
        if contact_max_length < 1:
            raise ValueError("contact_max_length must be at least 1")
        self.contact_max_length = int(contact_max_length)
        self.map_out_channels = int(map_out_channels)
        if do_sigmoid:
            self.activation = LogisticActivation(x0=0.5, k=20)

        self.embedding = embedding
        self.contact = contact

        if self.do_w:
            self.theta = nn.Parameter(torch.FloatTensor([theta_init]))
            self.lambda_ = nn.Parameter(torch.FloatTensor([lambda_init]))

        self.do_pool = do_pool
        self.pool_size = pool_size
        self.maxPool = nn.MaxPool2d(pool_size, padding=pool_size // 2)

        self.gamma = nn.Parameter(torch.FloatTensor([gamma_init]))

        self.clip()

        self.register_buffer("xx", torch.arange(2000))

        ## added aug
        k = 8
        ## need to adjust after set the dims of foldseek and backbone embedding
        D = self.embedding.nout  # = 100
        h = 16
        self.seq_bilstm = nn.LSTM(
            input_size=D,
            hidden_size=h,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        d = 2 * h  # global vector dim after BiLSTM
        # add/mul/abs from ESM2 plus each pooled modality, summed or concatenated
        fused_terms = 1 if self.global_fusion == "sum" else 1 + len(self.pooled_modalities)
        in_dim = 3 * d * fused_terms

        heads = 1  # must divide d; use 2 or 1 if needed

        self.sa0 = nn.MultiheadAttention(embed_dim=d, num_heads=heads, batch_first=True)
        self.sa1 = nn.MultiheadAttention(embed_dim=d, num_heads=heads, batch_first=True)

        self.ln0_1 = nn.LayerNorm(d)
        self.ln0_2 = nn.LayerNorm(d)
        self.ln1_1 = nn.LayerNorm(d)
        self.ln1_2 = nn.LayerNorm(d)

        self.ff0 = ResidualFFN(d, dropout)
        self.ff1 = ResidualFFN(d, dropout)

        # attention pooling heads
        self.pool0 = nn.Linear(d, 1)
        self.pool1 = nn.Linear(d, 1)

        self.clf = PairClassifierTokens(
            d_model=self.classifier_d_model,
            grid=grid_size,
            p_drop=dropout,
            use_input_norm=True,
            clamp_in=5.0,
            g_fused_dim=in_dim,
            map_in_channels=self.map_out_channels + len(self.pooled_modalities),
            map_noise_std=map_noise_std,
            use_map_stage2=use_map_stage2,
        )

    def clip(self):
        """
        Clamp model values

        :meta private:
        """
        self.contact.clip()

        with torch.no_grad():
            if self.do_w:
                self.theta.clamp_(0, 1)
                self.lambda_.clamp_(min=0)

            self.gamma.clamp_(0, 3)

    def embed(self, x):
        """
        Project down input language model embeddings into low dimension using projection module

        :param z: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z: torch.Tensor
        :return: D-SCRIPT projection :math:`(b \\times N \\times d)`
        :rtype: torch.Tensor
        """
        if self.embedding is None:
            return x
        else:
            x = x.to(dtype=next(self.embedding.parameters()).dtype)
            return self.embedding(x)

    def _compress_contact_embedding(self, embedding):
        target_length = min(embedding.shape[1], self.contact_max_length)
        if target_length == embedding.shape[1]:
            return embedding
        return F.adaptive_avg_pool1d(
            embedding.transpose(1, 2),
            target_length,
        ).transpose(1, 2)

    def cpred(
        self,
        inputs,
        return_sequence_embeddings=False,
        compute_contact=True,
    ):
        """
        Project down input language model embeddings into low dimension using projection module

        :param z0: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z0: torch.Tensor
        :param z1: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z1: torch.Tensor
        :return: Predicted contact map :math:`(b \\times N \\times M)`
        :rtype: torch.Tensor
        """
        e0 = self.embed(inputs.z0)
        e1 = self.embed(inputs.z1)
        seq_e0 = e0
        seq_e1 = e1

        if inputs.embed_foldseek:
            e0 = torch.concat([e0, inputs.f0], dim=2)
            e1 = torch.concat([e1, inputs.f1], dim=2)

        if inputs.embed_backbone:
            e0 = torch.concat([e0, inputs.b0], dim=2)
            e1 = torch.concat([e1, inputs.b1], dim=2)

        if compute_contact:
            contact_e0 = self._compress_contact_embedding(e0)
            contact_e1 = self._compress_contact_embedding(e1)
            C = self.contact.predict(self.contact.cmap(contact_e0, contact_e1))
        else:
            C = e0.new_zeros((e0.shape[0], 1, 1, 1))
        ###added augment
        # print("e0 shape:", e0.shape)
        # print("e1 shape:", e1.shape)
        # Keep the sequence encoder on projected LM embeddings only so optional
        # structural channels can widen the contact input without breaking the LSTM.
        h0, _ = self.seq_bilstm(seq_e0)  # [1,N,d]
        h1, _ = self.seq_bilstm(seq_e1)  # [1,M,d]

        # --- self-attention block for seq0
        x0_attn, _ = self.sa0(h0, h0, h0, need_weights=False)  # [1,N,d]
        x0 = self.ln0_1(h0 + x0_attn)
        x0_ff = self.ff0(x0)
        x0 = self.ln0_2(x0 + x0_ff)  # [1,N,d]

        # --- self-attention block for seq1
        x1_attn, _ = self.sa1(h1, h1, h1, need_weights=False)  # [1,M,d]
        x1 = self.ln1_1(h1 + x1_attn)
        x1_ff = self.ff1(x1)
        x1 = self.ln1_2(x1 + x1_ff)  # [1,M,d]

        # --- attention pooling (learned weighted sum)
        a0 = self.pool0(x0)  # [1,N,1]
        a1 = self.pool1(x1)  # [1,M,1]
        w0 = torch.softmax(a0, dim=1)  # [1,N,1]
        w1 = torch.softmax(a1, dim=1)  # [1,M,1]
        p0 = (w0 * x0).sum(dim=1)  # [1,d]
        p1 = (w1 * x1).sum(dim=1)  # [1,d]

        int_add = p0 + p1  # [B,d]
        int_mul = p0 * p1  # [B,d]
        int_abs = (p0 - p1).abs()  # [B,d]
        # int_sub = p0 - p1  # [B,d]
        # Unused: the global pair feature keeps only the three symmetric terms
        # (sum, product, absolute difference), so the signed difference is never
        # concatenated. Computing it changed nothing in the forward pass.

        # print("int0, int1 shape:", int0.shape, int1.shape)
        ### added return int0, int1
        outputs = (C, int_add, int_mul, int_abs)
        if return_sequence_embeddings:
            return (*outputs, x0, x1)
        return outputs

    def _build_interaction_inputs(
        self,
        z0,
        z1,
        ### Foldseek embedding added
        embed_foldseek=False,
        f0=None,
        f1=None,
        ### Backbone embedding added
        embed_backbone=False,
        b0=None,
        b1=None,
    ):
        """
        Project down input language model embeddings into low dimension using projection module

        :param z0: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z0: torch.Tensor
        :param z1: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z1: torch.Tensor
        :return: Predicted contact map, predicted probability of interaction :math:`(b \\times N \\times d_0), (1)`
        :rtype: torch.Tensor, torch.Tensor
        """
        return InteractionInputs(
            z0,
            z1,
            embed_foldseek=embed_foldseek,
            f0=f0,
            f1=f1,
            embed_backbone=embed_backbone,
            b0=b0,
            b1=b1,
        )

    @staticmethod
    def _reverse_inputs(inputs: InteractionInputs) -> InteractionInputs:
        return InteractionInputs(
            inputs.z1,
            inputs.z0,
            pooled0=inputs.pooled1, pooled1=inputs.pooled0,
            embed_foldseek=inputs.embed_foldseek,
            f0=inputs.f1,
            f1=inputs.f0,
            embed_backbone=inputs.embed_backbone,
            b0=inputs.b1,
            b1=inputs.b0,
        )

    def map_predict(self, *args, **kwargs):
        """Return deploy-time predictions averaged over both protein orders."""
        forward_outputs, reverse_outputs = self.map_predict_directions(*args, **kwargs)
        forward_map, forward_logit, forward_feat = forward_outputs
        reverse_map, reverse_logit, reverse_feat = reverse_outputs
        # Reversing protein order swaps the residue axes.  Square grid-pooled
        # maps hid this alignment requirement; raw N x M maps require it.
        aligned_map = 0.5 * (forward_map + reverse_map.transpose(-2, -1))
        return (
            aligned_map,
            0.5 * (forward_logit + reverse_logit),
            0.5 * (forward_feat + reverse_feat),
        )

    def predict(
        self,
        z0,
        z1,
        embed_foldseek=False,
        f0=None,
        f1=None,
        embed_backbone=False,
        b0=None,
        b1=None,
    ):
        """
        Project down input language model embeddings into low dimension using projection module

        :param z0: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z0: torch.Tensor
        :param z1: Language model embedding :math:`(b \\times N \\times d_0)`
        :type z1: torch.Tensor
        :return: Predicted probability of interaction
        :rtype: torch.Tensor, torch.Tensor
        """
        _, phat, _ = self.map_predict(
            z0,
            z1,
            embed_foldseek=embed_foldseek,
            f0=f0,
            f1=f1,
            embed_backbone=embed_backbone,
            b0=b0,
            b1=b1,
        )
        return phat

    def forward(
        self,
        z0,
        z1,
        embed_foldseek=False,
        f0=None,
        f1=None,
        embed_backbone=False,
        b0=None,
        b1=None,
    ):
        """
        :meta private:
        """
        return self.predict(
            z0,
            z1,
            embed_foldseek=embed_foldseek,
            f0=f0,
            f1=f1,
            embed_backbone=embed_backbone,
            b0=b0,
            b1=b1,
        )
