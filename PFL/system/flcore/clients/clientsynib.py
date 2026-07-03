# -*- coding: utf-8 -*-
"""
ClientSynIB (paired with SynIBWrapper)

This client is fully aligned with the SynIB/FedSynIB design:

Phase-1 (Global / Invariant):
  - Predict with invariant branch only: logits = clf_s(z_s)  (phase="s_only")
  - Optimize ONLY shared parameters (encoder, z_s heads, clf_s)
  - Objective:
        CE(logits_s, y)
      + gamma * KL( q(z_s|x) || N(proto_y, I) )              (class-conditional invariance)
      + beta  * CapacityPenalty( KL( q(z_s|x) || N(0, I) ) ) (Scheme-A: target-KL or free-bits)
    (No reconstruction in Phase-1.)

Phase-2 (Local / Synergistic):
  - Predict with residual gain: logits = clf_s(stopgrad(z_s)) + clf_p(z_p)  (phase="full", detach_s=True)
  - Freeze shared branch (including BN running stats) to prevent "hidden contamination"
  - Optimize ONLY personalized parameters (z_p heads, clf_p)
  - Objective:
        CE(logits_full, y) + beta_spec * relu(KL(q(z_p|x)||N(0,I))/dim - kappa_spec)

Communication:
  - Upload ONLY a snapshot of shared parameters taken right after Phase-1.
  - BN running stats are treated as client-local (FedBN-style) by default.

Required model interface:
  - Model supports SynIBWrapper-style forward:
        model(x, return_latent=True, phase="s_only"/"full", detach_s=..., deterministic=...)
    returning a dict with keys:
        logits, mu_s, logvar_s, mu_p, logvar_p, (optionally z_s, z_p)
  - Model defines:
        model.shared_param_names : list[str] of state_dict keys/parameter names for shared aggregation

This file intentionally does NOT modify your original CIBWrapper.
"""
import copy
import time
import logging
from typing import Dict, Optional, Tuple, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from flcore.clients.clientbase import Client
from utils.data_utils import add_backdoor_pattern_tensor


def contrastive_proto_loss(mu_s, y, prototypes_mu, temp=0.5):
    """
    mu_s: [B, D]
    y: [B]
    prototypes_mu: [num_classes, D]
    """
    # 1. 归一化 (关键！消除模长塌陷的影响，只看方向一致性)
    mu_s_norm = F.normalize(mu_s, dim=1)
    proto_norm = F.normalize(prototypes_mu, dim=1)

    # 2. 计算相似度矩阵 (Cosine Similarity)
    logits = torch.mm(mu_s_norm, proto_norm.t())  # [B, num_classes]
    logits = logits / temp

    # 3. Cross Entropy
    return F.cross_entropy(logits, y)
# -----------------------------
# ClientSynIB
# -----------------------------
class ClientSynIB(Client):
    """
    SynIB client with strict two-phase training and Scheme-A capacity control.
    """

    def __init__(self, config, id, train_samples, test_samples, init_model):
        super().__init__(config, id, train_samples, test_samples, init_model)

        # -------- defaults --------
        self.beta = 1e-3  # capacity penalty multiplier
        self.gamma = 1.0  # KL-to-prototype multiplier
        self.beta_spec = 1e-3
        self.kappa_spec = 0.05
        self.spec_kl_warmup_rounds = 10
        self.use_shared_aug = True
        self.shared_aug_hflip_prob = 0.5
        self.shared_aug_crop_ratio = 0.0625
        self.shared_aug_color_jitter = 0.05
        self.loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        # Scheme-A capacity control
        self.cap_mode = "target_kl"  # {"target_kl", "free_bits"}
        self.target_kl = 0.05  # kappa (normalized per-dim, averaged over batch)
        self.free_bits = 0.0  # tau (normalized per-dim), used when cap_mode="free_bits"

        # Server-provided prototypes: [num_classes, z_dim]
        self.prototype_mu: Optional[torch.Tensor] = None
        self.prototype_logvar: Optional[torch.Tensor] = None  # [C,d]
        self.class_m2_sum = None  # [num_classes, z_dim], sum of E[z^2]

        # proto stats to upload: per-class sum/count of mu_s, accumulated on device
        self.class_mu_sum = None
        self.class_count = None

        # upload snapshot (shared params after Phase-1)
        self._shared_state_to_upload: Optional[Dict[str, torch.Tensor]] = None

        # cache BN modules belonging to shared branch (to freeze in Phase-2)
        self._shared_bn_modules: Optional[List[nn.Module]] = None
        self._shared_bn_param_names = None
        # -------- parse config robustly --------
        algo_cfg = config.algo_hyperparam.FedSynIB
        if algo_cfg is not None:
            def _cfg_value(name, default):
                raw = getattr(algo_cfg, name, default)
                return getattr(raw, "value", raw)

            def _cfg_bool(name, default):
                value = _cfg_value(name, default)
                if isinstance(value, str):
                    return value.strip().lower() in ("1", "true", "yes", "y", "on")
                return bool(value)

            self.beta = float(_cfg_value("beta", self.beta))
            self.gamma = float(_cfg_value("gamma", self.gamma))
            self.beta_spec = float(_cfg_value("beta_spec", self.beta_spec))
            self.kappa_spec = float(_cfg_value("kappa_spec", self.kappa_spec))
            self.spec_kl_warmup_rounds = int(_cfg_value("spec_kl_warmup_rounds", self.spec_kl_warmup_rounds))
            self.use_shared_aug = _cfg_bool("use_shared_aug", self.use_shared_aug)
            self.shared_aug_hflip_prob = float(_cfg_value("shared_aug_hflip_prob", self.shared_aug_hflip_prob))
            self.shared_aug_crop_ratio = float(_cfg_value("shared_aug_crop_ratio", self.shared_aug_crop_ratio))
            self.shared_aug_color_jitter = float(_cfg_value("shared_aug_color_jitter", self.shared_aug_color_jitter))

            self.cap_mode = str(_cfg_value("cap_mode", self.cap_mode))
            self.target_kl = float(_cfg_value("target_kl", self.target_kl))
            self.free_bits = float(_cfg_value("free_bits", self.free_bits))
        logging.info(
            "\n".join([
                "========== Algo Hyperparameters ==========",
                f"beta={self.beta}",
                f"gamma={self.gamma}",
                f"beta_spec={self.beta_spec}",
                f"kappa_spec={self.kappa_spec}",
                f"spec_kl_warmup_rounds={self.spec_kl_warmup_rounds}",
                f"use_shared_aug={self.use_shared_aug}",
                f"shared_aug_hflip_prob={self.shared_aug_hflip_prob}",
                f"shared_aug_crop_ratio={self.shared_aug_crop_ratio}",
                f"shared_aug_color_jitter={self.shared_aug_color_jitter}",
                f"cap_mode={self.cap_mode}",
                f"target_kl={self.target_kl}",
                f"free_bits={self.free_bits}",
                "========================================="
            ])
        )
        if self.cap_mode not in ("target_kl", "free_bits"):
            logging.warning(f"[ClientSynIB] Unknown cap_mode={self.cap_mode}, fallback to target_kl.")
            self.cap_mode = "target_kl"
        self.train_loader = None
        self._shared_names = set(getattr(self.model, "shared_param_names", []))
        self._collect_shared_bn_param_names()
        self._shared_bn_names = set(getattr(self, "_shared_bn_param_names", set()) or set())
        self.p_model = copy.deepcopy(self.model)

    # -----------------------------
    # server interaction
    # -----------------------------
    def set_prototypes(self, prototype_mu=None, prototype_logvar=None):
        self.prototype_mu = None if prototype_mu is None else prototype_mu.to(self.device).detach()
        self.prototype_logvar = None if prototype_logvar is None else prototype_logvar.to(self.device).detach()


    def _set_phase_trainable(self, phase: str):
        # phase in {"phase1", "phase2"}
        if phase == "phase1":
            # 只训练 shared + shared_bn affine（如果你需要）
            for n, p in self.model.named_parameters():
                p.requires_grad = (n in self._shared_names) or (n in self._shared_bn_names)
        else:
            # 只训练 personalized（非 shared、非 shared_bn）
            for n, p in self.model.named_parameters():
                p.requires_grad = (n not in self._shared_names) and (n not in self._shared_bn_names)

    def reset_proto_stats(self):
        self.class_mu_sum = None
        self.class_count = None
        self.class_m2_sum = None

    def get_proto_stats(self):
        return self.class_mu_sum, self.class_m2_sum, self.class_count

    def get_shared_state_to_upload(self) -> Dict[str, torch.Tensor]:
        if self._shared_state_to_upload is None:
            raise RuntimeError("Shared snapshot is None. Did you run Phase-1 before upload?")
        return self._shared_state_to_upload

    # -----------------------------
    # KL utilities
    # -----------------------------
    @staticmethod
    def _kl_diag_to_unit_var(mu_q: torch.Tensor, logvar_q: torch.Tensor, mu_p: torch.Tensor) -> torch.Tensor:
        """
        KL( N(mu_q, diag(exp(logvar_q))) || N(mu_p, I) ), returns [B], normalized by dim.
        """
        logvar_q = torch.clamp(logvar_q, min=-30.0, max=20.0)
        var_q = torch.exp(logvar_q)
        k = mu_q.shape[1]
        kl = 0.5 * (var_q + (mu_q - mu_p) ** 2 - 1.0 - logvar_q).sum(dim=1)
        return kl / float(k)

    @staticmethod
    def _kl_per_dim_to_standard_normal(mu_q: torch.Tensor, logvar_q: torch.Tensor) -> torch.Tensor:
        """
        Per-dimension KL for diag Gaussian to N(0,1):
          KL_j = 0.5 * (var + mu^2 - 1 - logvar)
        Returns [B, d].
        """
        logvar_q = torch.clamp(logvar_q, min=-30.0, max=20.0)
        var_q = torch.exp(logvar_q)
        return 0.5 * (var_q + mu_q * mu_q - 1.0 - logvar_q)

    def _capacity_penalty(self, mu_s: torch.Tensor, logvar_s: torch.Tensor) -> torch.Tensor:
        """
        Scheme-A capacity control based on KL(q(z_s|x)||N(0,I)).

        - target_kl: beta * relu( mean(KL) - kappa )
        - free_bits: beta * mean( sum_j relu(KL_j - tau) / d )
          (i.e., do not penalize the first tau nats per dim; prevents collapse without encouraging large capacity)
        """
        if self.cap_mode == "target_kl":
            kl0 = self._kl_diag_to_unit_var(mu_s, logvar_s, torch.zeros_like(mu_s))
            kl_mean = kl0.mean()
            return F.relu(kl_mean - self.target_kl)

        # free_bits
        kl_dim = self._kl_per_dim_to_standard_normal(mu_s, logvar_s)  # [B,d]
        # normalized per-dim (nats)
        penalty = F.relu(kl_dim - self.free_bits).mean(dim=1)  # average over dims
        return penalty.mean()

    @staticmethod
    def _kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Per-dimension KL(q(z|x)||N(0,I)) for a diagonal Gaussian, averaged over
        the batch. This uses the same capacity scale as target_kl for z_inv.
        """
        logvar = torch.clamp(logvar, min=-30.0, max=20.0)
        kl_per_sample = -0.5 * torch.sum(
            1.0 + logvar - mu.pow(2) - logvar.exp(),
            dim=1
        )
        return kl_per_sample.mean() / float(mu.shape[1])

    def _spec_capacity_penalty(self, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        spec_kl = self._kl_to_standard_normal(mu_p, logvar_p)
        spec_capacity_loss = torch.clamp(spec_kl - float(self.kappa_spec), min=0.0)
        return spec_kl, spec_capacity_loss

    def _beta_spec_eff(self) -> float:
        warmup_rounds = int(getattr(self, "spec_kl_warmup_rounds", 0))
        if warmup_rounds > 0:
            ratio = min(1.0, float(self.curr_round) / float(warmup_rounds))
        else:
            ratio = 1.0
        return float(self.beta_spec) * ratio

    def _augment_shared_batch(self, x: torch.Tensor) -> torch.Tensor:
        """
        Weak tensor augmentation for Phase-1 only. DG datasets are cached as
        normalized tensors, so augmentation is applied after CPU->GPU transfer.
        Phase-2 receives the original batch and is not affected.
        """
        if (not self.use_shared_aug) or x.dim() != 4:
            return x

        x_aug = x
        bsz, _, height, width = x_aug.shape

        crop_ratio = max(0.0, float(self.shared_aug_crop_ratio))
        pad_h = int(round(height * crop_ratio))
        pad_w = int(round(width * crop_ratio))
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x_aug, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
            top = torch.randint(0, 2 * pad_h + 1, (1,)).item() if pad_h > 0 else 0
            left = torch.randint(0, 2 * pad_w + 1, (1,)).item() if pad_w > 0 else 0
            x_aug = x_pad[:, :, top:top + height, left:left + width]

        hflip_prob = min(1.0, max(0.0, float(self.shared_aug_hflip_prob)))
        if hflip_prob > 0.0:
            flip_mask = (torch.rand(bsz, 1, 1, 1, device=x_aug.device) < hflip_prob)
            x_aug = torch.where(flip_mask, torch.flip(x_aug, dims=[3]), x_aug)

        jitter = max(0.0, float(self.shared_aug_color_jitter))
        if jitter > 0.0:
            view_shape = (bsz, 1, 1, 1)
            contrast = 1.0 + (torch.rand(view_shape, device=x_aug.device) * 2.0 - 1.0) * jitter
            brightness = (torch.rand(view_shape, device=x_aug.device) * 2.0 - 1.0) * jitter
            img_mean = x_aug.mean(dim=(2, 3), keepdim=True)
            x_aug = (x_aug - img_mean) * contrast + img_mean + brightness

        return x_aug

    # -----------------------------
    # Shared snapshot + proto stats
    # -----------------------------
    def _snapshot_shared_params(self):
        shared_names = getattr(self.model, "shared_param_names", None)
        if shared_names is None:
            raise RuntimeError("Model must define `shared_param_names` for SynIB aggregation.")
        st = self.model.state_dict()
        snap = {}
        for n in shared_names:
            if n in st:
                snap[n] = st[n].detach().clone()
        self._shared_state_to_upload = snap

    @torch.no_grad()
    def _accumulate_class_mu(self, mu_s: torch.Tensor, y: torch.Tensor):
        mu = mu_s.detach()
        y_idx = y.detach().long()
        if self.class_mu_sum is None:
            self.class_mu_sum = torch.zeros(
                self.num_classes, mu.size(1), dtype=mu.dtype, device=mu.device
            )
            self.class_count = torch.zeros(self.num_classes, dtype=torch.long, device=mu.device)
        self.class_mu_sum.index_add_(0, y_idx, mu)
        self.class_count.index_add_(0, y_idx, torch.ones_like(y_idx, dtype=torch.long))

    @torch.no_grad()
    def _accumulate_class_moments(self, mu_s, logvar_s, y):
        mu = mu_s.detach()
        m2 = mu * mu + torch.exp(logvar_s.detach())  # E[z^2]
        y_idx = y.detach().long()

        if self.class_mu_sum is None:
            self.class_mu_sum = torch.zeros(
                self.num_classes, mu.size(1), dtype=mu.dtype, device=mu.device
            )
            self.class_m2_sum = torch.zeros_like(self.class_mu_sum)
            self.class_count = torch.zeros(self.num_classes, dtype=torch.long, device=mu.device)
        elif self.class_m2_sum is None:
            self.class_m2_sum = torch.zeros_like(self.class_mu_sum)

        self.class_mu_sum.index_add_(0, y_idx, mu)
        self.class_m2_sum.index_add_(0, y_idx, m2)
        self.class_count.index_add_(0, y_idx, torch.ones_like(y_idx, dtype=torch.long))



    # -----------------------------
    # BN freezing for shared branch
    # -----------------------------
    def _collect_shared_bn_modules(self):
        if self._shared_bn_modules is not None:
            return

        bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        shared_modules = []

        # Try to discover shared modules by attribute names in SynIBWrapper
        for attr in ("encoder", "head_mu_s", "head_logvar_s", "clf_s"):
            if hasattr(self.model, attr):
                shared_modules.append(getattr(self.model, attr))

        bn_list = []
        for mod in shared_modules:
            for m in mod.modules():
                if isinstance(m, bn_types):
                    bn_list.append(m)
        self._shared_bn_modules = bn_list

    def _collect_shared_bn_param_names(self):
        if getattr(self, "_shared_bn_param_names", None) is not None:
            return
        self._collect_shared_bn_modules()
        names = set()

        # 方式A：通过 module object 反查它在模型里的全名（稳）
        bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        for mname, m in self.model.named_modules():
            if isinstance(m, bn_types):
                if m in (self._shared_bn_modules or []):
                    for pn, _ in m.named_parameters(recurse=False):
                        names.add(f"{mname}.{pn}" if mname else pn)

        self._shared_bn_param_names = names

    def _set_shared_bn_eval(self, eval_mode: bool):
        self._collect_shared_bn_modules()
        if not self._shared_bn_modules:
            return
        for bn in self._shared_bn_modules:
            if eval_mode:
                bn.eval()
            else:
                bn.train()

    def _set_shared_branch_eval(self, eval_mode: bool):
        """
        Freeze/unfreeze the *shared/global branch forward behavior* (Dropout, BN, etc.).
        This is stronger than _set_shared_bn_eval, and avoids stochastic z_s in Phase-2.
        """
        shared_modules = []
        for attr in ("encoder", "head_mu_s", "head_logvar_s", "clf_s"):
            if hasattr(self.model, attr):
                shared_modules.append(getattr(self.model, attr))
        for mod in shared_modules:
            if eval_mode:
                mod.eval()
            else:
                mod.train()

    # -----------------------------
    # gradient masking
    # -----------------------------
    def _mask_grads(self, keep_shared: bool):
        shared_names = set(getattr(self.model, "shared_param_names", []))

        # 关键：Phase1 放行 shared BN 的 affine 参数（但仍不聚合，因为不在 shared_names）
        self._collect_shared_bn_param_names()
        shared_bn_params = getattr(self, "_shared_bn_param_names", set()) or set()

        for n, p in self.model.named_parameters():
            if p.grad is None:
                continue

            if keep_shared:
                is_shared = (n in shared_names)
                is_shared_bn = (n in shared_bn_params)  # ✅ 正确判断
                if (not is_shared) and (not is_shared_bn):
                    p.grad = None
            else:
                # Phase2：
                if n in shared_names:
                    p.grad = None
                if n in shared_bn_params:
                    p.grad = None

    # -----------------------------
    # parameter sync (shared only)
    # -----------------------------
    def set_parameters(self, global_model):
        local_state = self.model.state_dict()
        global_state = global_model.state_dict()

        shared_names = getattr(self.model, "shared_param_names", None)
        if shared_names is None:
            raise RuntimeError("Model must define `shared_param_names`.")

        for name in shared_names:
            if name in local_state and name in global_state:
                local_state[name].copy_(global_state[name])

        self.model.load_state_dict(local_state)
        self.p_model = copy.deepcopy(self.model)

    def get_beta_sigmoid(self, total_steps=100, end=10.0):
        """
        S型增长 (平滑过渡)
        """
        # 将 step 映射到 sigmoid 的有效区间 (例如 -6 到 6)
        x = -6 + 12 * (self.curr_round / total_steps)
        sigmoid_value = 1 / (1 + math.exp(-x))

        return self.beta + (end - self.beta) * sigmoid_value

    def _gamma_eff(self):
        gamma = self.gamma
        coff = min(self.curr_round / 10, 1)
        return gamma * coff


    def _forward_eval_logits(self, x):
        if self.dg_flag and self.dg_leave_one:
            self.model.to(self.device)
            return self.model(
                x,
                return_latent=False,
                phase="s_only",
                detach_p=True,
                deterministic=True,
            )
        return self.p_model(x)

    def adapt_global_branch_bn_buffers(self, reset_running_stats: bool = False):
        self.model.to(self.device)
        bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
        shared_modules = []
        for attr in ("encoder", "head_mu_s", "head_logvar_s", "clf_s"):
            if hasattr(self.model, attr):
                shared_modules.append(getattr(self.model, attr))

        bn_modules = []
        seen = set()
        for module in shared_modules:
            for child in module.modules():
                if isinstance(child, bn_types) and id(child) not in seen:
                    bn_modules.append(child)
                    seen.add(id(child))

        if len(bn_modules) == 0:
            logging.info(f"[Client {self.id}] FedSynIB leave-one BN adaptation skipped: no global-branch BN.")
            return

        self.model.eval()
        if reset_running_stats:
            for bn in bn_modules:
                bn.reset_running_stats()
        for bn in bn_modules:
            bn.train()
        for p in self.model.parameters():
            p.requires_grad_(False)

        loader = self.load_train_data(drop_last=False)
        with torch.no_grad():
            for x, _ in loader:
                if isinstance(x, list):
                    x = x[0]
                x = x.to(self.device, non_blocking=True)
                _ = self.model(
                    x,
                    return_latent=False,
                    phase="s_only",
                    detach_p=True,
                    deterministic=True,
                )

        for p in self.model.parameters():
            p.requires_grad_(True)
        self.model.eval()
        logging.info(f"[Client {self.id}] FedSynIB leave-one adapted global-branch BN buffers.")

    def test_metrics(self, backdoor_evaluate=False, use_val=False):
        if not use_val:
            testloaderfull = self.load_test_data()
        else:
            testloaderfull = self.load_val_data()
        self.model.eval()

        test_acc = None
        test_num = 0

        self.p_model.eval()
        with torch.no_grad():
            for x, y in testloaderfull:
                # print("DEBUG x.shape =", getattr(x, "shape", None), "type =", type(x))
                if backdoor_evaluate:
                    x, y = add_backdoor_pattern_tensor(x, y, insert_num=x.shape[0])

                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                output = self._forward_eval_logits(x)
                batch_correct = (torch.argmax(output, dim=1) == y).sum()
                if test_acc is None:
                    test_acc = batch_correct
                else:
                    test_acc = test_acc + batch_correct

                test_num += int(y.shape[0])

        return int(test_acc.item()) if test_acc is not None else 0, test_num, 0

    # -----------------------------
    # main: two-phase training
    # -----------------------------
    def train(self):
        start_time = time.time()
        self.model.to(self.device)
        self.model.train()
        self.reset_proto_stats()

        # -------------------------
        # Phase 1: Global invariant learning
        # -------------------------
        self._set_phase_trainable("phase1")
        trainloader = self.train_loader
        for _epoch in range(self.local_steps // 2):
            # ---- Phase1 meters ----
            m_ce = 0.0
            m_klp = 0.0
            m_cap = 0.0
            m_gam = 0.0
            m_loss = 0.0
            m_kl0 = 0.0  # optional: mean KL(q||N(0,I))
            m_n = 0

            for batch in trainloader:
                x, y = batch if (isinstance(batch, (tuple, list)) and len(batch) == 2) else batch
                if isinstance(x, list):
                    x = x[0]
                x = x.to(self.device)
                y = y.to(self.device)
                #
                # logging.info(f'min: {x.min()}')
                # logging.info(f'max: {x.max()}')

                self.optimizer.zero_grad(set_to_none=True)
                x_shared = self._augment_shared_batch(x)

                # Strict Phase-1: invariant-only prediction (z_p does NOT contribute)
                try:
                    out = self.model(
                        x_shared,
                        return_latent=True,
                        phase="s_only",
                        detach_p=True,  # safe even if unused
                        deterministic=False,
                    )
                except TypeError as e:
                    raise TypeError(
                        "Your model does not support SynIBWrapper forward signature. "
                        "Please use SynIBWrapper (phase/detach_s/detach_p)."
                    ) from e

                logits = out["logits"]
                mu_s, logvar_s = out["mu_s"], out["logvar_s"]

                ce = self.loss(logits, y)

                # Conditional invariance: KL to class prototype prior (if available)
                if (self.prototype_mu is not None) and (self.prototype_logvar is not None):
                    mu_p = self.prototype_mu[y].detach()
                    lv_p = self.prototype_logvar[y].detach()
                    # kl_ps = kl_diag_to_diag(mu_s, logvar_s, mu_p, lv_p)  # [B], per-dim
                    # kl_proto = kl_ps.mean()
                    kl_proto = contrastive_proto_loss(mu_s, y, self.prototype_mu)
                else:
                    kl_proto = torch.tensor(0.0, device=self.device)

                # if self.prototype_mu is not None:
                #     kl_proto = proto_align_loss(mu_s, self.prototype_mu, y, mode="nmse", detach_proto=True)
                # else:
                #     kl_proto = torch.tensor(0.0, device=self.device)

                # if self.prototype_mu is not None:
                #     kl_proto = proto_align_cosine(mu_s, self.prototype_mu, y, detach_proto=True)
                # else:
                #     kl_proto = torch.tensor(0.0, device=self.device)


                cap_pen = self._capacity_penalty(mu_s, logvar_s)

                gamma_eff = self._gamma_eff()
                beta_eff = self.get_beta_sigmoid(100, self.beta)
                loss_global = ce + gamma_eff * kl_proto + beta_eff * cap_pen

                # loss_global = ce + self.gamma * kl_proto + cap_pen
                # ---- Phase1 logging accumulate (no logic change) ----
                with torch.no_grad():
                    bsz = int(y.size(0))
                    m_ce += float(ce.detach().item()) * bsz
                    m_klp += float(kl_proto.detach().item()) * bsz
                    m_cap += float(cap_pen.detach().item()) * bsz
                    m_gam += float(gamma_eff) * bsz
                    m_loss += float(loss_global.detach().item()) * bsz
                    # optional: track KL to N(0,I) to see capacity pressure
                    kl0_mean = float(
                        self._kl_diag_to_unit_var(mu_s, logvar_s, torch.zeros_like(mu_s)).mean().detach().item())
                    m_kl0 += kl0_mean * bsz
                    m_n += bsz

                loss_global.backward()

                # # update only shared params
                # self._mask_grads(keep_shared=True)
                # max_norm = 1.0  # 常见 0.5 / 1.0 / 5.0
                # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
                self.optimizer.step()
                # accumulate prototype stats
                # self._accumulate_class_mu(mu_s, y)
                self._accumulate_class_moments(mu_s, logvar_s, y)

            if m_n > 0:
                logging.info(
                    f"[Client {self.id}] Phase1 epoch={_epoch + 1}/{self.local_steps} "
                    f"shared_ce={m_ce / m_n:.4f}  cci_loss={m_klp / m_n:.4f}  "
                    f"inv_kl={m_kl0 / m_n:.4f}  inv_capacity_loss={m_cap / m_n:.6f}  "
                    f"gamma_eff={m_gam / m_n:.4f}  shared_total_loss={m_loss / m_n:.4f}"
                )

            if self.learning_rate_decay:
                self.learning_rate_scheduler.step()

        # snapshot shared params for upload (IMPORTANT)
        self._snapshot_shared_params()

        # -------------------------
        # Phase 2: Local synergistic refinement
        # -------------------------
        # Freeze shared BN buffers (running stats) to avoid hidden contamination
        self._set_shared_bn_eval(True)
        self._set_shared_branch_eval(True)
        self._set_phase_trainable("phase2")
        trainloader = self.train_loader
        for _epoch in range(self.local_steps // 2):
            # ---- Phase2 meters ----
            m_ce2 = 0.0
            m_spec_kl = 0.0
            m_spec_cap = 0.0
            m_beta_spec = 0.0
            m_loss2 = 0.0
            m_n2 = 0

            for batch in trainloader:
                x, y = batch if (isinstance(batch, (tuple, list)) and len(batch) == 2) else batch
                if isinstance(x, list):
                    x = x[0]
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)

                # Strict Phase-2: stop-grad through z_s, learn residual with z_p
                out = self.model(
                    x,
                    return_latent=True,
                    phase="full",
                    detach_s=True,
                    deterministic=True,
                )
                logits = out["logits"]
                ce_local = self.loss(logits, y)

                spec_kl, spec_capacity_loss = self._spec_capacity_penalty(out["mu_p"], out["logvar_p"])
                beta_spec_eff = self._beta_spec_eff()

                loss_local = (
                    ce_local
                    + float(beta_spec_eff) * spec_capacity_loss
                )

                # ---- Phase2 logging accumulate (no logic change) ----
                with torch.no_grad():
                    bsz = int(y.size(0))
                    m_ce2 += float(ce_local.detach().item()) * bsz
                    m_spec_kl += float(spec_kl.detach().item()) * bsz
                    m_spec_cap += float(spec_capacity_loss.detach().item()) * bsz
                    m_beta_spec += float(beta_spec_eff) * bsz
                    m_loss2 += float(loss_local.detach().item()) * bsz
                    m_n2 += bsz

                loss_local.backward()

                # update only personalized params in model
                # self._mask_grads(keep_shared=False)
                self.optimizer.step()
            if m_n2 > 0:
                logging.info(
                    f"[Client {self.id}] Phase2 epoch={_epoch + 1}/{self.local_steps} "
                    f"local_ce={m_ce2 / m_n2:.4f}  spec_kl={m_spec_kl / m_n2:.4f}  "
                    f"spec_capacity_loss={m_spec_cap / m_n2:.6f}  "
                    f"beta_spec_effective={m_beta_spec / m_n2:.6f}  "
                    f"total_local_loss={m_loss2 / m_n2:.4f}"
                )

        # restore BN train state
        self._set_shared_bn_eval(False)
        self._set_shared_branch_eval(False)

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time
