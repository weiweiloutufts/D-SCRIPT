"""Bidirectional contact model with learned interface latents and token fusion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interaction_res_bidirect_att_contact import (
    InteractionInputs,
    ModelInteraction as BaseModelInteraction,
    PairClassifierTokens,
)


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
        neighborhood_radius: int = 0,
        cross_protein_attention: bool = False,
        attention_temperature: float = 0.5,
        latent_dim: int = 64,
        map_token_grid: int = 4,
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
        if neighborhood_radius < 0:
            raise ValueError("neighborhood_radius must be non-negative")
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
        self.neighborhood_radius = int(neighborhood_radius)
        self.cross_protein_attention = bool(cross_protein_attention)
        self.attention_temperature = float(attention_temperature)
        self.map_token_grid = int(map_token_grid)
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
        if self.cross_protein_attention:
            # Shared parameters in both directions preserve protein-swap symmetry.
            self.cross_protein_attn = nn.MultiheadAttention(
                d_model,
                transformer_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.cross_protein_attn_dropout = nn.Dropout(dropout)
            self.cross_protein_attn_norm = nn.LayerNorm(d_model)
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
        self.logit_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.token_type, std=0.02)
        nn.init.normal_(self.map_position, std=0.02)
        nn.init.normal_(self.interface_query, std=0.02)
        nn.init.normal_(self.negative_interface_query, std=0.02)
        nn.init.zeros_(self.interface_logit_head.bias)
        nn.init.zeros_(self.negative_interface_logit_head.bias)
        nn.init.zeros_(self.logit_head.bias)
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

    def _attend_sequence(
        self, sequence: torch.Tensor, queries: torch.Tensor | None = None
    ):
        values = self.sequence_proj(sequence)
        return self._attend_values(values, queries)

    def _attend_values(
        self, values: torch.Tensor, queries: torch.Tensor | None = None
    ):
        if queries is None:
            queries = self.interface_query
        queries = queries.expand(values.shape[0], -1, -1)
        scores = torch.einsum("bkd,bld->bkl", queries, values)
        scores = scores / (self.d_model**0.5 * self.attention_temperature)
        soft_attention = torch.softmax(scores, dim=-1)
        selected_count = min(self.hard_topk, soft_attention.shape[-1])
        selected = soft_attention.topk(selected_count, dim=-1).indices
        hard_attention = torch.zeros_like(soft_attention).scatter_(-1, selected, 1.0)
        if self.neighborhood_radius:
            # Include residues within +/- radius of every selected residue.  Padding
            # keeps expansion from wrapping across either sequence boundary.
            hard_attention = F.max_pool1d(
                hard_attention.flatten(0, 1).unsqueeze(1),
                kernel_size=2 * self.neighborhood_radius + 1,
                stride=1,
                padding=self.neighborhood_radius,
            ).squeeze(1).unflatten(0, soft_attention.shape[:2])
        hard_attention = hard_attention / hard_attention.sum(dim=-1, keepdim=True)
        attention = hard_attention + soft_attention - soft_attention.detach()
        attended = torch.einsum("bkl,bld->bkd", attention, values)
        return attended, attention

    def classify_from_feat(
        self,
        feat: torch.Tensor,
        sequence0: torch.Tensor | None = None,
        sequence1: torch.Tensor | None = None,
        map_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        
        batch_size = feat.shape[0]
        feat = self.feature_norm(feat)
        original_feature = self.original_feature_proj(feat)
        original = original_feature.unsqueeze(1) + self.token_type[:, 0:1]
        
        if map_features is None:
            map_tokens = original_feature.new_zeros(
                batch_size, self.map_token_grid**2, self.d_model
            )
        else:
            pooled_map = F.adaptive_avg_pool2d(
                map_features, (self.map_token_grid, self.map_token_grid)
            )
            map_tokens = self.map_token_proj(pooled_map.flatten(2).transpose(1, 2))
        map_tokens = map_tokens + self.map_position + self.token_type[:, 1:2]
        if sequence0 is not None and sequence1 is not None:
            values0 = self.sequence_proj(sequence0)
            values1 = self.sequence_proj(sequence1)
            if getattr(self, "cross_protein_attention", False):
                cross0, _ = self.cross_protein_attn(
                    values0, values1, values1, need_weights=False
                )
                cross1, _ = self.cross_protein_attn(
                    values1, values0, values0, need_weights=False
                )
                values0 = self.cross_protein_attn_norm(
                    values0 + self.cross_protein_attn_dropout(cross0)
                )
                values1 = self.cross_protein_attn_norm(
                    values1 + self.cross_protein_attn_dropout(cross1)
                )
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
        else:
            # Feature mixup has no residue sequences. Retain learned interface
            # queries while training the global transformer path.
            interface = self.interface_query.expand(batch_size, -1, -1)
            negative_interface = self.negative_interface_query.expand(
                batch_size, -1, -1
            )
            self.last_interface_attention = None
            self.last_negative_interface_attention = None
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
        tokens = torch.cat((original, map_tokens, transformer_interfaces), dim=1)
        encoded = self.transformer(tokens)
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
        combined = torch.cat(
            (transformed_original, original_feature, pooled_map, *interface_features),
            dim=-1,
        )
        latent = self.interaction_head(combined)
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


class ModelInteraction(BaseModelInteraction):
    def __init__(
        self,
        *args,
        interface_d_model: int = 128,
        num_interface_tokens: int = 4,
        num_negative_interface_tokens: int | None = None,
        interface_transformer_mode: str = "negative",
        interface_transformer_layers: int = 2,
        interface_transformer_heads: int = 4,
        interface_transformer_dropout: float | None = None,
        interface_hard_topk: int = 4,
        interface_neighborhood_radius: int = 0,
        interface_cross_protein_attention: bool = False,
        interface_attention_temperature: float = 0.5,
        interface_latent_dim: int = 64,
        interface_map_token_grid: int = 4,
        **kwargs,
    ):
        dropout = float(args[3] if len(args) > 3 else kwargs.get("dropout", 0.2))
        # Keep the base model unchanged by default; disable its second map
        # refinement stage only for this interface-latent variant.
        kwargs["use_map_stage2"] = False
        super().__init__(*args, **kwargs)
        if interface_transformer_dropout is None:
            interface_transformer_dropout = dropout
        self.clf = InterfaceLatentClassifier(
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
            neighborhood_radius=interface_neighborhood_radius,
            cross_protein_attention=interface_cross_protein_attention,
            attention_temperature=interface_attention_temperature,
            latent_dim=interface_latent_dim,
            map_token_grid=interface_map_token_grid,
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

        C, g_add, g_mul, int_abs, int_sub, sequence0, sequence1 = self.cpred(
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

        global_feature = torch.cat((g_add, g_mul, int_abs, int_sub), dim=1)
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
