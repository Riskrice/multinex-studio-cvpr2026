"""Multinex & Multinex-Nano (CVPR 2026) Network Architectures.

Implements the dual-branch Multi-Prior Retinex Residual models from:
    "Multinex: Lightweight Low-Light Image Enhancement via Multi-prior Retinex"
    Brateanu, Mu, Ancuti, and Ancuti — CVPR 2026 (arXiv:2604.10359).

Architecture overview:
    Input RGB I in [0, 1]^(B x 3 x H x W)
      ├─► IlluminationExtractor ─► L_stack (B x K_L x H x W)
      │     └─► Stem -> [Pre] -> Prior-Guided 7x7 DW Attn -> Mid -> Head_luma -> L_hat (1 ch)
      └─► ChrominanceExtractor  ─► C_stack (B x K_C x H x W)
            └─► Stem -> [Pre] -> Prior-Guided 7x7 DW Attn -> Mid -> Head_chroma -> C_hat (3 ch)
      └─► Retinex Residual Fusion:
            Delta = C_hat * L_hat
            Output = I + Delta   (when retinex_residual=True)

Parameter layout matches official CVPR 2026 checkpoints strictly (``strict=True``)
while exposing a ``forward_with_trace()`` API for full scientific inspection of
intermediate prior stacks, attention masks, and Retinex residuals.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from multinex_studio.core.blocks import (
    ActivationSpec,
    ConvBNAct,
    DWSeparableConv,
    MSEFBlock,
    count_parameters,
)
from multinex_studio.core.priors import ChrominanceExtractor, IlluminationExtractor


@dataclass
class ForwardTrace:
    """Intermediate scientific representations captured during a Multinex forward pass."""

    output: torch.Tensor
    illum_priors: dict[str, torch.Tensor]
    chroma_priors: dict[str, torch.Tensor]
    illum_attn_map: torch.Tensor | None
    chroma_attn_map: torch.Tensor | None
    luma_hat: torch.Tensor
    chroma_hat: torch.Tensor
    retinex_delta: torch.Tensor


class _BaseMultinex(nn.Module):
    """Shared dual-branch Multi-Prior Retinex residual backbone."""

    _min_channels: int = 8
    _has_pre_stage: bool = True
    _msef_layernorm: bool = True

    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        base_channels: int = 32,
        use_depthwise: bool = True,
        per_illum_proj: bool = True,
        reduction_ratio: int = 16,
        width_mult: float = 1.0,
        target_params: int | None = None,
        illum_flags: dict[str, bool] | None = None,
        act: ActivationSpec = nn.SiLU,
        chroma_flags: dict[str, bool] | None = None,
        per_chroma_proj: bool = True,
        use_illum_attn: bool = True,
        use_chroma_attn: bool = True,
        illum_mid: int = 1,
        chroma_mid: int = 1,
        luma_head_act: str | None = "sigmoid",
        chroma_head_act: str | None = "tanh",
        retinex_residual: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.use_depthwise = use_depthwise
        self.per_illum_proj = per_illum_proj
        self.per_chroma_proj = per_chroma_proj
        self.reduction_ratio = reduction_ratio
        self.base_channels = base_channels
        self.width_mult = width_mult
        self.act = act
        self.eps = eps
        self.luma_head_act = luma_head_act
        self.chroma_head_act = chroma_head_act
        self.retinex_residual = retinex_residual
        self.use_illum_attn = use_illum_attn
        self.use_chroma_attn = use_chroma_attn
        self.illum_mid_depth = illum_mid
        self.chroma_mid_depth = chroma_mid

        self.illum_extractor = IlluminationExtractor(illum_flags)
        self.chroma_extractor = ChrominanceExtractor(chroma_flags)
        self.K_L = self.illum_extractor.num_channels
        self.K_C = self.chroma_extractor.num_channels

        # Depthwise 7x7 spatial attention directly over raw prior stacks
        self.illum_att = nn.Conv2d(
            max(1, self.K_L),
            max(1, self.K_L),
            kernel_size=7,
            stride=1,
            padding=3,
            groups=max(1, self.K_L),
            bias=True,
        )
        self.chroma_att = nn.Conv2d(
            max(1, self.K_C),
            max(1, self.K_C),
            kernel_size=7,
            stride=1,
            padding=3,
            groups=max(1, self.K_C),
            bias=True,
        )

        self._build_width_dependent_layers(self._compute_channels(self.width_mult))

        if target_params is not None:
            self._fit_param_budget(target_params)

    def _compute_channels(self, width_mult: float) -> int:
        return max(self._min_channels, int(round(self.base_channels * width_mult)))

    def _make_block(self, c_in: int, c_out: int) -> nn.Sequential:
        conv_layer = (
            DWSeparableConv(c_in, c_out, k=3, s=1, p=1, act=self.act)
            if self.use_depthwise
            else ConvBNAct(c_in, c_out, k=3, s=1, p=1, act=self.act)
        )
        if self._has_pre_stage:
            return nn.Sequential(
                MSEFBlock(c_in, self.reduction_ratio, use_layernorm=self._msef_layernorm),
                conv_layer,
                MSEFBlock(c_out, self.reduction_ratio, use_layernorm=self._msef_layernorm),
            )
        return nn.Sequential(
            conv_layer,
            MSEFBlock(c_out, self.reduction_ratio, use_layernorm=self._msef_layernorm),
        )

    def _make_stack_blocks(self, c_in: int, c_out: int, depth: int) -> nn.Module:
        if depth <= 0:
            return nn.Identity()
        return nn.Sequential(*[self._make_block(c_in, c_out) for _ in range(depth)])

    def _build_width_dependent_layers(self, channels: int) -> None:
        self.C = channels
        k_l = max(1, self.K_L)
        k_c = max(1, self.K_C)

        self.illum_stem = nn.Conv2d(k_l, channels, kernel_size=1, bias=True)
        self.chroma_stem = nn.Conv2d(k_c, channels, kernel_size=1, bias=True)

        if self.per_illum_proj:
            self.illum_att_proj: nn.Module = nn.ModuleList(
                [nn.Conv2d(1, channels, 1, 1, 0, bias=True) for _ in range(k_l)]
            )
        else:
            self.illum_att_proj = nn.Conv2d(k_l, channels, 1, 1, 0, bias=True)

        if self.per_chroma_proj:
            self.chroma_att_proj: nn.Module = nn.ModuleList(
                [nn.Conv2d(1, channels, 1, 1, 0, bias=True) for _ in range(k_c)]
            )
        else:
            self.chroma_att_proj = nn.Conv2d(k_c, channels, 1, 1, 0, bias=True)

        if self._has_pre_stage:
            self.illum_pre_seq = self._make_stack_blocks(channels, channels, self.illum_mid_depth)
            self.chroma_pre_seq = self._make_stack_blocks(channels, channels, self.chroma_mid_depth)

        self.illum_mid_seq = self._make_stack_blocks(channels, channels, self.illum_mid_depth)
        self.chroma_mid_seq = self._make_stack_blocks(channels, channels, self.chroma_mid_depth)

        self.head_luma = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.head_chroma = nn.Conv2d(channels, self.out_ch, kernel_size=1, bias=True)

    def _fit_param_budget(self, target_params: int) -> None:
        """Binary-search ``width_mult`` to match the paper's parameter budget."""
        lo, hi = 0.25, self.width_mult
        best = self.width_mult
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            self.width_mult = mid
            self._build_width_dependent_layers(self._compute_channels(mid))
            if count_parameters(self) <= target_params:
                best = mid
                lo = mid
            else:
                hi = mid
        self.width_mult = best
        # Note: mirrors paper behavior where final loop width is retained if exact,
        # otherwise rebuilds to best valid width only when exceeding budget.
        if count_parameters(self) > target_params:
            self._build_width_dependent_layers(self._compute_channels(best))

    @staticmethod
    def _project_attention(att: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        if isinstance(proj, nn.ModuleList):
            out: torch.Tensor | None = None
            for idx, layer in enumerate(proj):
                term = layer(att[:, idx : idx + 1])
                out = term if out is None else out + term
            assert out is not None
            return out
        return proj(att)

    @staticmethod
    def _apply_head_act(x: torch.Tensor, kind: str | None) -> torch.Tensor:
        if kind is None:
            return x
        key = kind.lower()
        if key == "sigmoid":
            return torch.sigmoid(x)
        if key == "tanh":
            return torch.tanh(x)
        if key == "relu":
            return F.relu(x, inplace=False)
        return x

    def _forward_core(
        self,
        x: torch.Tensor,
        capture_trace: bool = False,
    ) -> tuple[torch.Tensor, ForwardTrace | None]:
        batch, _, height, width = x.shape
        rgb_in = x

        l_stack = self.illum_extractor(x)
        if self.K_L == 0:
            l_stack = x.new_zeros((batch, 1, height, width))
        c_stack = self.chroma_extractor(x)
        if self.K_C == 0:
            c_stack = x.new_zeros((batch, 1, height, width))

        f_l = self.illum_stem(l_stack)
        f_c = self.chroma_stem(c_stack)

        if self._has_pre_stage:
            f_l = self.illum_pre_seq(f_l)
            f_c = self.chroma_pre_seq(f_c)

        l_mask: torch.Tensor | None = None
        if self.use_illum_attn:
            l_att = self.illum_att(l_stack)
            l_mask = torch.sigmoid(self._project_attention(l_att, self.illum_att_proj))
            f_l = f_l * l_mask
        f_l = self.illum_mid_seq(f_l)

        c_mask: torch.Tensor | None = None
        if self.use_chroma_attn:
            c_att = self.chroma_att(c_stack)
            c_mask = torch.sigmoid(self._project_attention(c_att, self.chroma_att_proj))
            f_c = f_c * c_mask
        f_c = self.chroma_mid_seq(f_c)

        l_hat = self._apply_head_act(self.head_luma(f_l), self.luma_head_act)
        c_hat = self._apply_head_act(self.head_chroma(f_c), self.chroma_head_act)

        retinex_delta = c_hat * l_hat
        out = retinex_delta + rgb_in if self.retinex_residual else retinex_delta

        if not capture_trace:
            return out, None

        illum_named = {
            name: l_stack[:, i : i + 1]
            for i, name in enumerate(self.illum_extractor.channel_names)
        }
        chroma_named = {
            name: c_stack[:, i : i + 1]
            for i, name in enumerate(self.chroma_extractor.channel_names)
        }
        trace = ForwardTrace(
            output=out,
            illum_priors=illum_named,
            chroma_priors=chroma_named,
            illum_attn_map=l_mask.mean(dim=1, keepdim=True) if l_mask is not None else None,
            chroma_attn_map=c_mask.mean(dim=1, keepdim=True) if c_mask is not None else None,
            luma_hat=l_hat,
            chroma_hat=c_hat,
            retinex_delta=retinex_delta,
        )
        return out, trace

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self._forward_core(x, capture_trace=False)
        return out

    def forward_with_trace(self, x: torch.Tensor) -> ForwardTrace:
        """Run inference and return all intermediate priors, attention masks, and Retinex maps."""
        _, trace = self._forward_core(x, capture_trace=True)
        assert trace is not None
        return trace

    def param_count(self) -> int:
        return count_parameters(self)


class Multinex(_BaseMultinex):
    """Multinex Lightweight Architecture (~45K parameters, CVPR 2026)."""

    _min_channels = 8
    _has_pre_stage = True
    _msef_layernorm = True


class MultinexNano(_BaseMultinex):
    """Multinex-Nano Ultra-Micro Architecture (~0.7K parameters, CVPR 2026)."""

    _min_channels = 3
    _has_pre_stage = False
    _msef_layernorm = False


def build_model_from_config(config_or_path: str | Path | dict) -> _BaseMultinex:
    """Instantiate ``Multinex`` or ``MultinexNano`` from a YAML file or config dict."""
    if isinstance(config_or_path, (str, Path)):
        with open(config_or_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    else:
        cfg = config_or_path

    variant = str(cfg.get("variant", "multinex")).lower()
    model_kwargs = dict(cfg.get("model", cfg))
    if variant in ("multinex", "lightweight", "45k"):
        return Multinex(**model_kwargs)
    if variant in ("multinex_nano", "multinexnano", "nano", "0.7k"):
        return MultinexNano(**model_kwargs)
    raise ValueError(f"Unknown Multinex variant: {variant!r}")
