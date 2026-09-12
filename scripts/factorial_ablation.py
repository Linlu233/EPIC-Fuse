from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from models.aslam import ASLAMSSMAttn, pairwise_compose


@dataclass(frozen=True)
class FactorConfiguration:
    enhanced_backbone: bool
    ssaf_head: bool
    adaptive_gate: bool

    @property
    def code(self) -> str:
        return "".join(
            "1" if enabled else "0"
            for enabled in (self.enhanced_backbone, self.ssaf_head, self.adaptive_gate)
        )

    @property
    def variant_name(self) -> str:
        return f"factorial_eb{self.code[0]}_ssaf{self.code[1]}_gate{self.code[2]}"

    @property
    def is_default(self) -> bool:
        return self.enhanced_backbone and self.ssaf_head and self.adaptive_gate

    def as_dict(self) -> dict[str, bool | str]:
        return {
            "code": self.code,
            "variant_name": self.variant_name,
            "enhanced_backbone": self.enhanced_backbone,
            "ssaf_head": self.ssaf_head,
            "adaptive_gate": self.adaptive_gate,
        }

    @classmethod
    def from_code(cls, code: str) -> "FactorConfiguration":
        normalized = code.strip()
        if len(normalized) != 3 or any(character not in "01" for character in normalized):
            raise ValueError(
                "Factor code must contain three bits: enhanced_backbone, ssaf_head, adaptive_gate"
            )
        return cls(*(character == "1" for character in normalized))


class PlainPairControl(nn.Module):
    def __init__(self, hidden_channels: int, dropout: float):
        super().__init__()
        self.context = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.score_head = nn.Linear(hidden_channels, 1)

    def forward(self, base_fused: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.context(base_fused)
        expert_logits = self.score_head(context).view(-1)
        return expert_logits, context


class FactorialAblationWrapper(nn.Module):
    """External factorial wrapper around an unchanged ASLAMSSMAttn instance."""

    FACTOR_SEMANTICS = {
        "enhanced_backbone": {
            "on": "ResidualGCN + local/global encoder + selective mixer + residual node fusion",
            "off": "ResidualGCN only; local/global encoder, selective mixer, and node fusion are skipped",
        },
        "ssaf_head": {
            "on": "Original five-token attention and nine-token selective-attention expert paths",
            "off": "Plain MLP expert over the shared base_fused edge representation",
        },
        "adaptive_gate": {
            "on": "Original per-edge gate; with SSAF off it receives four copies of base_fused",
            "off": "One trainable global sigmoid gate shared by all candidate edges",
        },
    }

    def __init__(
        self,
        core_model: ASLAMSSMAttn,
        configuration: FactorConfiguration,
        hidden_channels: int,
        dropout: float,
    ):
        super().__init__()
        self.core = core_model
        self.configuration = configuration
        self.plain_pair_control = (
            PlainPairControl(
                hidden_channels=hidden_channels,
                dropout=dropout,
            )
            if not configuration.ssaf_head
            else None
        )
        if configuration.adaptive_gate:
            self.register_parameter("global_gate_logit", None)
        else:
            self.global_gate_logit = nn.Parameter(torch.tensor(0.0))
        self._freeze_inactive_core_modules()

    def _freeze_inactive_core_modules(self) -> None:
        if not self.configuration.enhanced_backbone:
            self._freeze_module(self.core.local_global_encoder)
            self._freeze_module(self.core.selective_mixer)
            self._freeze_module(self.core.node_fusion)
        if not self.configuration.ssaf_head:
            self._freeze_module(self.core.pair_attention)
            self._freeze_module(self.core.ssm_pair_fusion)
            if self.configuration.adaptive_gate:
                self._unfreeze_module(self.core.ssm_pair_fusion.edge_gate)
            self._freeze_module(self.core.residual_fusion)
            self._freeze_module(self.core.fusion_scorer)
        elif not self.configuration.adaptive_gate:
            self._freeze_module(self.core.ssm_pair_fusion.edge_gate)

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _unfreeze_module(module: nn.Module) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(True)

    def total_parameter_count(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))

    def active_parameter_count(self) -> int:
        return int(
            sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        )

    def factor_metadata(self) -> dict[str, Any]:
        return {
            **self.configuration.as_dict(),
            "semantics": self.FACTOR_SEMANTICS,
            "default_delegates_to_core": self.configuration.is_default,
            "total_parameters": self.total_parameter_count(),
            "active_parameters": self.active_parameter_count(),
        }

    def _forward_impl(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        heuristics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        attribute_repr = self.core.attribute_encoder(x)
        base_structure_repr = self.core.base_structure_encoder(x, edge_index)
        if self.configuration.enhanced_backbone:
            local_global_repr, multi_scale = self.core.local_global_encoder(x, edge_index)
            scale_repr = self.core.selective_mixer(multi_scale)
            structure_repr = self.core.node_fusion(
                torch.cat([base_structure_repr, local_global_repr, scale_repr], dim=-1)
            ) + base_structure_repr
        else:
            structure_repr = base_structure_repr

        attribute_pair = torch.cat(
            [pairwise_compose(attribute_repr, edge_label_index), heuristics], dim=-1
        )
        structure_pair = torch.cat(
            [pairwise_compose(structure_repr, edge_label_index), heuristics], dim=-1
        )
        attribute_logits = self.core.attribute_scorer(attribute_pair).view(-1)
        structure_logits = self.core.structure_scorer(structure_pair).view(-1)

        base_gate = torch.sigmoid(
            self.core.base_fusion_gate(torch.cat([attribute_pair, structure_pair], dim=-1))
        )
        base_fused = (
            base_gate * structure_pair[:, : base_gate.size(-1)]
            + (1.0 - base_gate) * attribute_pair[:, : base_gate.size(-1)]
        )
        base_logits = self.core.base_fusion_scorer(base_fused).view(-1)

        if self.configuration.ssaf_head:
            attention_logits, attention_pooled = self.core.pair_attention(
                attribute_repr + structure_repr, edge_label_index, heuristics
            )
            expert_logits, pair_context, original_edge_alpha = self.core.ssm_pair_fusion(
                attr_repr=attribute_repr,
                struct_repr=structure_repr,
                edge_label_index=edge_label_index,
                heuristics=heuristics,
                base_fused=base_fused,
            )
            fused_context = self.core.residual_fusion(
                torch.cat([base_fused, pair_context, attention_pooled], dim=-1)
            ) + base_fused
            fusion_logits = self.core.fusion_scorer(fused_context).view(-1)
            expert_mix = (attention_logits + expert_logits + fusion_logits) / 3.0
            adaptive_alpha = original_edge_alpha
        else:
            if self.plain_pair_control is None:
                raise RuntimeError("Plain pair control was not initialized")
            expert_mix, fused_context = self.plain_pair_control(base_fused)
            adaptive_alpha = (
                torch.sigmoid(
                    self.core.ssm_pair_fusion.edge_gate(
                        torch.cat([base_fused, base_fused, base_fused, base_fused], dim=-1)
                    )
                ).view(-1)
                if self.configuration.adaptive_gate
                else None
            )

        if self.configuration.adaptive_gate:
            if adaptive_alpha is None:
                raise RuntimeError("Adaptive gate is enabled but no per-edge gate was produced")
            edge_alpha = adaptive_alpha
        else:
            if self.global_gate_logit is None:
                raise RuntimeError("Global gate was not initialized")
            edge_alpha = torch.sigmoid(self.global_gate_logit).expand_as(base_logits)
        fused_logits = (1.0 - edge_alpha) * base_logits + edge_alpha * expert_mix
        return attribute_logits, structure_logits, fused_logits, fused_context

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        heuristics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.configuration.is_default:
            return self.core(x, edge_index, edge_label_index, heuristics)
        attribute_logits, structure_logits, fused_logits, _ = self._forward_impl(
            x=x,
            edge_index=edge_index,
            edge_label_index=edge_label_index,
            heuristics=heuristics,
        )
        return attribute_logits, structure_logits, fused_logits

    def encode_edge_features(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        heuristics: torch.Tensor,
    ) -> torch.Tensor:
        if self.configuration.is_default:
            return self.core.encode_edge_features(x, edge_index, edge_label_index, heuristics)
        return self._forward_impl(
            x=x,
            edge_index=edge_index,
            edge_label_index=edge_label_index,
            heuristics=heuristics,
        )[3]
