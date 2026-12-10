# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf ``LoRAPatchHook`` class (breaks ``adapters.lora.{manager,patcher}`` cycle)."""

from __future__ import annotations

from typing import Any, cast

from synapse.errors import ContractValidationError


class LoRAPatchHook:
    """Forward hook that applies spatial mask-gated LoRA output."""

    def __init__(self, lora_delta: Any) -> None:
        self._delta = lora_delta
        self._handle: Any | None = None

    def attach(
        self,
        module: Any,
        mask: Any | None = None,
        module_name: str = "",
    ) -> None:
        """Register a forward hook on *module*."""
        import torch  # lazy

        if self._handle is not None:
            self.detach(module)

        delta = self._delta
        if not isinstance(delta, torch.Tensor):
            delta = torch.tensor(delta, dtype=torch.float32)

        target_dtype = module.weight.dtype
        target_device = module.weight.device
        delta = delta.to(device=target_device, dtype=target_dtype)

        _CROSS_ATTN_SUBS = (
            "cross_attn.to_k",
            "cross_attn.to_v",
            "attn2.to_k",
            "attn2.to_v",
            "add_k_proj",
            "add_v_proj",
        )
        if mask is not None and any(sub in module_name for sub in _CROSS_ATTN_SUBS):
            mask = None

        _cached_mask: Any | None = None
        if mask is not None:
            if not isinstance(mask, torch.Tensor):
                _cached_mask = torch.tensor(
                    mask,
                    dtype=target_dtype,
                    device=target_device,
                )
            else:
                _cached_mask = mask.to(device=target_device, dtype=target_dtype)

        _delta_cast = delta

        def _hook(
            mod: Any,
            inputs: Any,
            output: torch.Tensor,
        ) -> torch.Tensor:
            inp = inputs[0] if isinstance(inputs, tuple) else inputs
            inp_cast = inp.to(dtype=_delta_cast.dtype)
            lora_contrib = inp_cast @ _delta_cast.T
            lora_contrib = lora_contrib.to(dtype=output.dtype)

            if _cached_mask is not None:
                m = _cached_mask
                if lora_contrib.dim() == 3:
                    b_dim, l_dim, _ = lora_contrib.shape
                    if m.dim() == 3 and not (
                        m.shape[1] == l_dim and m.shape[2] == 1 and m.shape[0] in (1, b_dim)
                    ):
                        t_m, h_m, w_m = m.shape
                        tau = (t_m - 1) // 4 + 1
                        h16 = max(h_m // 2, 1)
                        w16 = max(w_m // 2, 1)
                        expected_l = tau * h16 * w16
                        if expected_l == l_dim:
                            m_5d = m.unsqueeze(0).unsqueeze(0)
                            m = torch.nn.functional.adaptive_avg_pool3d(
                                m_5d, (tau, h16, w16)
                            ).reshape(1, l_dim, 1)
                        elif t_m * h_m * w_m == l_dim:
                            m = m.reshape(1, l_dim, 1)
                        elif t_m * h_m * w_m == b_dim * l_dim:
                            m = m.reshape(b_dim, l_dim, 1)
                        else:
                            raise ContractValidationError(
                                f"3D video spatial mask shape {tuple(m.shape)} "
                                f"(pooled tokens={expected_l}, raw tokens={t_m * h_m * w_m}) "
                                f"does not match DiT token count L={l_dim} (B={b_dim}).",
                                agent_fix_hint=(
                                    "Ensure the Cryptomatte mask resolution aligns with "
                                    "the DiT spatial/temporal patch grid."
                                ),
                            )

                    if m.dim() == 1 and m.shape[0] == l_dim:
                        m = m.unsqueeze(0).unsqueeze(-1)
                    elif m.dim() == 2 and (m.shape == (b_dim, l_dim) or m.shape == (1, l_dim)):
                        m = m.unsqueeze(-1)
                    elif m.dim() >= 3 and m.numel() == b_dim * l_dim:
                        m = m.reshape(b_dim, l_dim, 1)
                    elif m.dim() >= 3 and m.numel() == l_dim:
                        m = m.reshape(1, l_dim, 1)
                    elif m.dim() == 3 and m.shape[1] == l_dim and m.shape[2] == 1:
                        pass
                    else:
                        raise ContractValidationError(
                            f"LoRA spatial mask shape {tuple(m.shape)} cannot be "
                            f"broadcast to lora_contrib shape ({b_dim}, {l_dim}, ...)",
                            agent_fix_hint=(
                                "Verify Cryptomatte mask resolution matches the "
                                "DiT's spatial token grid."
                            ),
                        )

                    if m.shape[0] == 1 and b_dim > 1:
                        m = m.expand(b_dim, -1, -1)
                else:
                    while m.dim() < lora_contrib.dim():
                        m = m.unsqueeze(-1)

                lora_contrib = lora_contrib * m
            return cast(torch.Tensor, output + lora_contrib)

        self._handle = module.register_forward_hook(_hook)

    def detach(self, module: Any) -> None:
        """Remove the forward hook from *module*."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


__all__ = ["LoRAPatchHook"]
