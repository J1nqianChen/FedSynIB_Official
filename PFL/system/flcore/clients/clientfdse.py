#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FDSE client implementation (aligned with the provided FLGo code),
adapted to this repo's Client interface.

Key behaviors aligned:
- Receive a mixed state_dict (shared + personalized) and load with strict=False.
- During local training, register forward hooks on BN layers whose module name contains 'bn',
  collect BN input feature statistics, and add the BN-consistency regularization when curr_round > 1.
"""

import copy
import time
import logging
from typing import List

import numpy as np
import torch
import torch.nn as nn

from flcore.clients.clientbase import Client


class clientFDSE(Client):
    def __init__(self, config, id, train_samples, test_samples, init_model):
        super().__init__(config, id, train_samples, test_samples, init_model)
        logging.info("FDSE client created")

        # algo params (same names as FLGo snippet)
        self.lmbd = config.algo_hyperparam.FDSE.lmbd.value
        self.beta = config.algo_hyperparam.FDSE.beta.value
        self.tau = config.algo_hyperparam.FDSE.tau.value
        def _cfg_value(name, default):
            raw = getattr(config.algo_hyperparam.FDSE, name, default)
            return getattr(raw, 'value', raw)

        self.leave_one_adapt_epochs = int(_cfg_value('leave_one_adapt_epochs',
                                                     _cfg_value('adapt_epochs', 1)))
        self.leave_one_adapt_lr = float(_cfg_value('leave_one_adapt_lr',
                                                   _cfg_value('adapt_lr', self.learning_rate)))


        # cache BN layers (modules) where name contains 'bn'
        self._bn_layers: List[nn.Module] = []
        self._refresh_bn_layers()
        self.dg_keyword = None




    def _refresh_bn_layers(self):
        """Collect BN layers whose module name contains 'bn' (aligned with FLGo key filtering)."""
        layers = []
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and ("bn" in name):
                layers.append(m)
        # keep unique in original order
        seen = set()
        uniq = []
        for m in layers:
            if id(m) not in seen:
                uniq.append(m)
                seen.add(id(m))
        self._bn_layers = uniq

    # clientfdse.py
    def set_parameters_from_dict(self, sd: dict):
        with torch.no_grad():
            self.model.load_state_dict(sd, strict=False)  # 缺失的 local_keys 会保留本地的
        self._refresh_bn_layers()

    def train(self):
        start_time = time.time()
        trainloader = self.load_train_data(origin=True)

        self.model.train()

        # Collect global BN stats before local training (aligned with FLGo)
        layers = self._bn_layers
        global_means = [l.running_mean.detach().clone().to(self.device) for l in layers if hasattr(l, "running_mean")]
        global_vars = [l.running_var.detach().clone().to(self.device) for l in layers if hasattr(l, "running_var")]

        # weights over layers: exp(beta * i) normalized
        if len(global_means) > 0:
            w = np.exp(np.array([self.beta * i for i in range(len(global_means))], dtype=np.float64))
            w = w / (w.sum() + 1e-12)
            weights = torch.tensor(w, device=self.device, dtype=torch.float32)
        else:
            weights = None

        feature_maps: List[torch.Tensor] = []

        def hook_fn(module, inp, out):
            # inp[0]: [B,C,H,W] or [B,C]
            x = inp[0]
            if x is None:
                return
            if x.dim() > 3:
                fm = x.mean(dim=0).mean(dim=-1).mean(dim=-1)  # C
            else:
                fm = x.mean(dim=0)  # C
            feature_maps.append(fm)

        hooks = []
        for l in layers:
            hooks.append(l.register_forward_hook(hook_fn))

        try:
            max_local_steps = self.local_steps
            for _ in range(max_local_steps):
                for _, (x, y) in enumerate(trainloader):
                    if isinstance(x, list):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)

                    self.optimizer.zero_grad()

                    out = self.model(x)
                    loss = self.loss(out, y)

                    # Regularization only if curr_round > 1 (same condition as FLGo: server.current_round > 1)
                    if self.curr_round > 1 and len(global_means) > 0 and weights is not None:
                        # feature_maps should have one entry per BN layer (in forward order)
                        # If mismatch happens, we take the min length (practical stability).
                        L = min(len(global_means), len(global_vars), len(feature_maps), len(layers))
                        if L > 0:
                            loss_mean = 0.0
                            loss_var = 0.0
                            for i in range(L):
                                g = global_means[i]
                                v = global_vars[i]
                                f = feature_maps[i]
                                ln = layers[i]

                                mf = f.mean(dim=0) if f.dim() > 0 else f
                                vf = f.var(dim=0, unbiased=False) if f.dim() > 0 else torch.zeros_like(f)

                                # fn/vn follow the FLGo code:
                                # fn = (1-mom)*running_mean + mom*mf
                                # vn = (1-mom)*running_var  + mom*vf
                                mom = float(getattr(ln, "momentum", 0.1) or 0.1)
                                fn = (1.0 - mom) * ln.running_mean + mom * mf
                                vn = (1.0 - mom) * ln.running_var + mom * vf

                                wi = weights[i]
                                loss_mean = loss_mean + wi * ((g - fn).pow(2)).mean()
                                loss_var = loss_var + wi * ((v.mean() - vn.mean()).pow(2))

                            loss_reg = loss_mean + loss_var
                            loss = loss + float(self.lmbd) * loss_reg

                    loss.backward()
                    self.optimizer.step()

                    # clear feature maps after each update (aligned with FLGo)
                    feature_maps.clear()

            if self.learning_rate_decay:
                self.learning_rate_scheduler.step()

        finally:
            for h in hooks:
                h.remove()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def adapt_leave_one_unseen(self):
        if self.leave_one_adapt_epochs <= 0:
            return

        for p in self.model.parameters():
            p.requires_grad_(False)

        trainable = []
        for name, p in self.model.named_parameters():
            if ('Up' in name) or ('Vbias' in name) or ('norm_V' in name):
                p.requires_grad_(True)
                trainable.append(p)

        if len(trainable) == 0:
            logging.warning('FDSE leave-one adaptation skipped: no DSE parameters were found.')
            return

        self._refresh_bn_layers()
        layers = self._bn_layers
        global_means = [l.running_mean.detach().clone().to(self.device) for l in layers if hasattr(l, "running_mean")]
        global_vars = [l.running_var.detach().clone().to(self.device) for l in layers if hasattr(l, "running_var")]
        if len(global_means) == 0:
            logging.warning('FDSE leave-one adaptation skipped: no BN statistics were found.')
            return

        w = np.exp(np.array([self.beta * i for i in range(len(global_means))], dtype=np.float64))
        w = w / (w.sum() + 1e-12)
        weights = torch.tensor(w, device=self.device, dtype=torch.float32)

        feature_stats = []

        def hook_fn(module, inp, out):
            x = inp[0]
            if x is None:
                return
            if x.dim() > 3:
                dims = (0, 2, 3)
            else:
                dims = (0,)
            feature_stats.append((x.mean(dim=dims), x.var(dim=dims, unbiased=False)))

        hooks = [l.register_forward_hook(hook_fn) for l in layers]
        optimizer = torch.optim.SGD(trainable, lr=self.leave_one_adapt_lr, momentum=0.9, weight_decay=1e-5)
        loader = self.load_train_data(drop_last=False)

        self.model.train()
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

        try:
            for _ in range(self.leave_one_adapt_epochs):
                for x, _ in loader:
                    if isinstance(x, list):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)

                    optimizer.zero_grad()
                    _ = self.model(x)

                    L = min(len(global_means), len(global_vars), len(feature_stats), len(layers))
                    if L == 0:
                        feature_stats.clear()
                        continue

                    loss_mean = 0.0
                    loss_var = 0.0
                    for i in range(L):
                        g = global_means[i]
                        v = global_vars[i]
                        mf, vf = feature_stats[i]
                        ln = layers[i]
                        mom = float(getattr(ln, "momentum", 0.1) or 0.1)
                        fn = (1.0 - mom) * ln.running_mean + mom * mf
                        vn = (1.0 - mom) * ln.running_var + mom * vf
                        loss_mean = loss_mean + weights[i] * ((g - fn).pow(2)).mean()
                        loss_var = loss_var + weights[i] * ((v.mean() - vn.mean()).pow(2))

                    loss = float(self.lmbd) * (loss_mean + loss_var)
                    loss.backward()
                    optimizer.step()
                    feature_stats.clear()
        finally:
            for h in hooks:
                h.remove()
            for p in self.model.parameters():
                p.requires_grad_(True)

