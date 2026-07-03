
# -*- coding: utf-8 -*-
"""
SynIBWrapper (BN-local variant)

A clean wrapper for SynIB/FedSynIB with **BatchNorm kept local (unshared)**:
- Split representation into invariant z_s and specific z_p
- Strictly support two-phase training:
    Phase-1 (global): logits = clf_s(z_s)               (z_p does NOT participate)
    Phase-2 (local) : logits = clf_s(stopgrad(z_s)) + clf_p(z_p)
- Variational heads for both z_s and z_p
- Provide shared/personalized param name lists for pFL aggregation.

BN handling:
- Any parameters belonging to BatchNorm layers (weight/bias) are forced into
  `personalized_param_names` (i.e., NOT aggregated), even if they reside inside encoder.
- BN running buffers (running_mean/var) are not parameters; ensure your client-side
  sync logic copies ONLY `shared_param_names` parameters (as you already do), so BN
  buffers remain local as well.

Assumptions:
- split_model has .base and .head (BaseHeadSplit style).
- We infer encoder output dim from split_model.head when possible.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn


def infer_enc_dim_from_head(head: nn.Module) -> int:
    """
    Best-effort infer of encoder output dimension.
    Works for common heads: nn.Linear, nn.Sequential containing Linear.
    """
    if isinstance(head, nn.Linear):
        return int(head.in_features)

    if isinstance(head, nn.Sequential):
        for m in head:
            if isinstance(m, nn.Linear):
                return int(m.in_features)

    for m in head.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)

    raise ValueError("Cannot infer enc_dim from head. Please pass enc_dim explicitly.")


class SynIBWrapper(nn.Module):
    """
    SynIB wrapper over a BaseHeadSplit-like model (split_model.base, split_model.head).

    Key design:
    - Two classifier branches:
        clf_s: shared, uses only z_s (global invariant capability)
        clf_p: personalized, uses only z_p (local residual gain)
      Full logits: logits = clf_s(z_s) + clf_p(z_p)

    BN-local policy:
    - All BatchNorm parameters are forced to personalized (unshared).
    """

    def __init__(
        self,
        split_model: nn.Module,
        z_dim: int,
        num_classes: int,
        enc_dim: Optional[int] = None,
    ):
        super().__init__()

        if not hasattr(split_model, "base") or not hasattr(split_model, "head"):
            raise ValueError(
                "SynIBWrapper expects a BaseHeadSplit-like model with .base and .head."
            )

        self.encoder = split_model.base

        if enc_dim is None:
            enc_dim = infer_enc_dim_from_head(split_model.head)

        self.enc_dim = int(enc_dim)
        self.z_dim = int(z_dim)
        self.num_classes = int(num_classes)

        # Variational heads (invariant)
        self.head_mu_s = nn.Linear(self.enc_dim, self.z_dim)
        self.head_logvar_s = nn.Linear(self.enc_dim, self.z_dim)

        # Variational heads (specific)
        self.head_mu_p = nn.Linear(self.enc_dim, self.z_dim)
        self.head_logvar_p = nn.Linear(self.enc_dim, self.z_dim)

        # Classifiers: split into shared/global and personalized/local
        self.clf_s = nn.Linear(self.z_dim, self.num_classes)  # shared
        self.clf_p = nn.Linear(self.z_dim, self.num_classes)  # personalized

        # ------------------------------------------------------------
        # BN-local: collect all BN parameter names in this module tree
        # ------------------------------------------------------------
        bn_param_names = set()
        for mname, m in self.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                for pn, _ in m.named_parameters(recurse=False):
                    # mname could be "" (self), but BN won't be root here in normal usage
                    bn_param_names.add(f"{mname}.{pn}" if mname else pn)

        self.bn_param_names = copy.deepcopy(bn_param_names)
        # ------------------------------------------------------------
        # Mark shared/personalized params by name (used by server aggregation)
        # ------------------------------------------------------------
        shared, personalized = [], []
        for name, _ in self.named_parameters():
            # Force BN params to be local (unshared)
            if name in bn_param_names:
                personalized.append(name)
                continue

            # Shared rule: invariant skeleton + shared head
            if (
                name.startswith("encoder")
                or name.startswith("head_mu_s")
                or name.startswith("head_logvar_s")
                or name.startswith("clf_s")
            ):
                shared.append(name)
            else:
                personalized.append(name)

        self.shared_param_names = shared
        self.personalized_param_names = personalized

    # ----------------------------
    # Sampling / latent utilities
    # ----------------------------
    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode_latent(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            h, mu_s, logvar_s, mu_p, logvar_p, z_s, z_p
        """
        h = self.encoder(x)

        mu_s = self.head_mu_s(h)
        logvar_s = self.head_logvar_s(h)

        mu_p = self.head_mu_p(h)
        logvar_p = self.head_logvar_p(h)

        z_s = self._reparameterize(mu_s, logvar_s, deterministic)
        z_p = self._reparameterize(mu_p, logvar_p, deterministic)

        return h, mu_s, logvar_s, mu_p, logvar_p, z_s, z_p

    # ----------------------------
    # Logits utilities (core)
    # ----------------------------
    def logits_s_only(self, z_s: torch.Tensor) -> torch.Tensor:
        """Phase-1 logits: only invariant branch contributes."""
        return self.clf_s(z_s)

    def logits_full(self, z_s: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
        """Full logits: shared invariant + personalized residual."""
        return self.clf_s(z_s) + self.clf_p(z_p)

    # ----------------------------
    # Forward
    # ----------------------------
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_latent: bool = False,
        deterministic: bool = False,
        phase: str = "full",
        detach_s: bool = False,
        detach_p: bool = False,
    ) -> Any:
        """
        Args:
            return_latent: return dict with logits and latent stats
            deterministic: use mu instead of sampling (eval)
            phase:
                - "s_only": logits = clf_s(z_s)                       (strict Phase-1)
                - "full"  : logits = clf_s(z_s) + clf_p(z_p)          (eval/inference)
            detach_s: stop-gradient through z_s (used in Phase-2 local training)
            detach_p: stop-gradient through z_p (rare; debugging)

        Typical SynIB usage:
            Phase-1: phase="s_only"
            Phase-2: phase="full", detach_s=True
        """
        _, mu_s, logvar_s, mu_p, logvar_p, z_s, z_p = self.encode_latent(
            x, deterministic=deterministic
        )

        if detach_s:
            z_s = z_s.detach()
        if detach_p:
            z_p = z_p.detach()

        if phase == "s_only":
            logits = self.logits_s_only(z_s)
        elif phase == "full":
            logits = self.logits_full(z_s, z_p)
        else:
            raise ValueError(f"Unknown phase='{phase}'. Use 's_only' or 'full'.")

        if not return_latent:
            return logits

        return {
            "logits": logits,
            "mu_s": mu_s,
            "logvar_s": logvar_s,
            "mu_p": mu_p,
            "logvar_p": logvar_p,
            "z_s": z_s,
            "z_p": z_p,
        }
