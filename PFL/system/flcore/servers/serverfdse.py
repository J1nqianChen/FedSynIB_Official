#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FDSE server implementation (aligned with the provided FLGo code),
adapted to this repo's Server interface (serveravg style) and kept clean.

Key behaviors aligned:
- Split model state_dict keys into:
  shared_weight_keys: keys containing any of ['Vshare', 'bn', 'head']
  local_keys: keys containing 'norm_V.running_' but NOT in shared_weight_keys
  personalized_weight_keys: remaining keys (excluding shared/local)
- Maintain per-client personalized states (client_states[cid]).
- Each round:
  1) collect client models (state_dicts)
  2) aggregate shared keys:
     - for 'running_' or 'num_batches_tracked': mean / sum as in FLGo code
     - for other shared weights: direction-normalize, solve QP for lambda, combine direction,
       then scale by mean(norms) and add current vector
  3) aggregate personalized keys:
     - per key: normalize vectors, compute similarity matrix, update each selected client's
       personalized weight as weighted average with softmax(sim/tau)
- Send model:
  - For each selected client, send composed model (shared + its personalized state).
"""

import copy
import logging
import os
import sys
from typing import Dict, List
import time
import numpy as np
import torch

try:
    import cvxopt
    from cvxopt import solvers as cvx_solvers
except Exception as e:
    cvxopt = None
    cvx_solvers = None

from flcore.servers.serverbase import Server
from flcore.clients.clientfdse import clientFDSE
from PFL.system.utils.data_utils import read_client_data


class FDSE(Server):
    def __init__(self, config, times, init_model):
        super().__init__(config, times, init_model)

        self.set_clients(config, clientFDSE)

        logging.info(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        logging.info("Finished creating FDSE server and clients.")

        # algo params (same as FLGo snippet)
        self.lmbd = config.algo_hyperparam.FDSE.lmbd.value
        self.beta = config.algo_hyperparam.FDSE.beta.value
        self.tau = config.algo_hyperparam.FDSE.tau.value

        # Build key partitions from current global_model
        shared_names = ['Vshare', 'bn', 'head']
        local_names = ['norm_V.running_']

        sd = self.global_model.state_dict()
        self.shared_weight_keys = [k for k in sd if any((s in k) for s in shared_names)]
        self.local_keys = [k for k in sd if any((s in k) for s in local_names) and (k not in self.shared_weight_keys)]
        self.personalized_weight_keys = [k for k in sd if (k not in self.shared_weight_keys) and (k not in self.local_keys)]

        # Initialize per-client personalized states
        per_state = {k: v.detach().cpu().clone() for k, v in sd.items() if k in self.personalized_weight_keys}
        self.client_states: List[Dict[str, torch.Tensor]] = [copy.deepcopy(per_state) for _ in range(self.num_clients)]

        # Client weights (computed like FLGo, though not used in shared aggregation in the snippet)
        client_weights = np.array([c.train_samples for c in self.clients], dtype=np.float64)
        client_weights = client_weights / (client_weights.sum() + 1e-12)
        self.client_weights = torch.from_numpy(client_weights).float().unsqueeze(-1).to(self.device)

        self.Budget = []

        if cvxopt is not None:
            cvx_solvers.options['show_progress'] = False  # silence by default

    # -----------------------------
    # Model sending: personalized packaging
    # -----------------------------
    # serverfdse.py
    def send_models(self):
        global_sd = self.global_model.state_dict()
        for client in self.selected_clients:
            cid = client.id
            client_sd = {k: global_sd[k].detach().cpu().clone() for k in self.shared_weight_keys}
            client_sd.update({k: v.detach().cpu().clone() for k, v in self.client_states[cid].items()})
            # 直接发 dict（不要发 tmp model）
            client.set_parameters_from_dict(client_sd)

    def prepare_leave_one_unseen_client(self, client):
        global_sd = self.global_model.state_dict()
        target_sd = {k: v.detach().cpu().clone() for k, v in global_sd.items()}

        for k in self.personalized_weight_keys:
            states = [cs[k].detach().cpu() for cs in self.client_states if k in cs]
            if len(states) > 0:
                if states[0].is_floating_point():
                    target_sd[k] = torch.stack(states, dim=0).mean(dim=0)
                else:
                    target_sd[k] = torch.stack(states, dim=0).max(dim=0).values

        for k in self.local_keys:
            states = []
            for src_client in self.clients:
                src_sd = src_client.model.state_dict()
                if k in src_sd and torch.is_tensor(src_sd[k]):
                    states.append(src_sd[k].detach().cpu())
            if len(states) == 0:
                continue
            if states[0].is_floating_point():
                target_sd[k] = torch.stack(states, dim=0).mean(dim=0)
            else:
                target_sd[k] = torch.stack(states, dim=0).max(dim=0).values

        client.set_parameters_from_dict(target_sd)
        client.adapt_leave_one_unseen()

    # -----------------------------
    # Receive models (clean)
    # -----------------------------
    def receive_models(self):
        assert len(self.selected_clients) > 0
        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []

        tot_samples = 0
        for client in self.selected_clients:
            self.uploaded_weights.append(client.train_samples)
            tot_samples += client.train_samples
            self.uploaded_ids.append(client.id)
            self.uploaded_models.append(client.model)

        tot_samples = max(1, tot_samples)
        self.uploaded_weights = [w / tot_samples for w in self.uploaded_weights]

    # -----------------------------
    # QP helpers (aligned with FLGo)
    # -----------------------------
    def quadprog(self, P, q, G, h, A, b):
        if cvxopt is None:
            raise ImportError("cvxopt is required for FDSE (QP solver). Please install cvxopt.")
        P = cvxopt.matrix(P.tolist())
        q = cvxopt.matrix(q.tolist(), tc='d')
        G = cvxopt.matrix(G.tolist())
        h = cvxopt.matrix(h.tolist())
        A = cvxopt.matrix(A.tolist())
        b = cvxopt.matrix(b.tolist(), tc='d')
        sol = cvx_solvers.qp(P, q.T, G.T, h.T, A.T, b)
        return np.array(sol['x'])

    def optim_lambda(self, grads: List[torch.Tensor]):
        """
        Solve:
          min 1/2 * lambda^T (2 J J^T) lambda
          s.t. sum(lambda)=1, 0<=lambda<=1
        where J rows are grad vectors (numpy).
        """
        n = len(grads)
        Jt = []
        for gi in grads:
            Jt.append(gi.detach().cpu().numpy().copy())
        Jt = np.array(Jt)

        P = 2.0 * np.dot(Jt, Jt.T)  # (n,n)
        q = np.array([[0.0] for _ in range(n)], dtype=np.float64)

        A = np.ones(n, dtype=np.float64).T
        b = np.array([1.0], dtype=np.float64)

        lb = np.array([0.0 for _ in range(n)], dtype=np.float64)
        ub = np.array([1.0 for _ in range(n)], dtype=np.float64)

        G = np.zeros((2 * n, n), dtype=np.float64)
        for i in range(n):
            G[i, i] = -1.0
            G[n + i, i] = 1.0

        h = np.zeros((2 * n, 1), dtype=np.float64)
        for i in range(n):
            h[i, 0] = -lb[i]
            h[n + i, 0] = ub[i]

        # silence stdout like FLGo snippet
        old_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")
        try:
            res = self.quadprog(P, q, G, h, A, b)
        finally:
            try:
                sys.stdout.close()
            except Exception:
                pass
            sys.stdout = old_stdout
        return res

    # -----------------------------
    # Core aggregation (FDSE)
    # -----------------------------
    def aggregate_parameters(self):
        assert len(self.uploaded_models) > 0

        # Collect client state_dicts
        mdicts: List[Dict[str, torch.Tensor]] = [m.state_dict() for m in self.uploaded_models]
        selected_ids = self.uploaded_ids

        # ---------
        # 1) Aggregate shared dict
        # ---------
        current_shared = {k: v for k, v in self.global_model.state_dict().items() if k in self.shared_weight_keys}
        shared_dicts = [{k: v for k, v in md.items() if k in self.shared_weight_keys} for md in mdicts]

        new_shared = {}
        for k in self.shared_weight_keys:
            # BN running stats / tracking buffers
            if ("running_" in k) or ("num_batches_tracked" in k):
                k_vecs = [md[k].detach().cpu() for md in shared_dicts]
                if "num_batches_tracked" in k:
                    new_shared[k] = torch.stack(k_vecs).sum(dim=0).squeeze(0)
                else:
                    # FLGo uses mean (client_weights weighted avg is commented out)
                    new_shared[k] = torch.stack(k_vecs).mean(dim=0).squeeze(0)
                continue

            # Other shared weights: conflict-aware directional combination
            shape = shared_dicts[0][k].shape
            crt_vec_k = current_shared[k].reshape(-1).to(self.device)

            # grads = (local - current) normalized by its norm
            k_vecs = [(md[k].reshape(-1).to(self.device) - crt_vec_k) for md in shared_dicts]
            k_norms = [t.norm() for t in k_vecs]
            k_vecs = [t / (tn + 1e-8) for t, tn in zip(k_vecs, k_norms)]

            op_lambda_k = self.optim_lambda(k_vecs)  # (n,1) numpy
            op_lambda_k = torch.tensor([ele[0] for ele in op_lambda_k], dtype=torch.float32, device=self.device)

            new_vec_k = (op_lambda_k.unsqueeze(0) @ torch.stack(k_vecs, dim=0))[0]  # (d,)
            new_shared[k] = (torch.stack(k_norms).mean() * new_vec_k + crt_vec_k).reshape(shape).detach().cpu()

        # Load shared updates into global model
        self.global_model.load_state_dict(new_shared, strict=False)

        # ---------
        # 2) Aggregate personalized dict (update client_states for selected clients)
        # ---------
        per_dicts = [{k: v for k, v in md.items() if k in self.personalized_weight_keys} for md in mdicts]

        for k in self.personalized_weight_keys:
            if "num_batches_tracked" in k:
                continue

            # Build normalized vectors for similarity
            vecs = [md[k].reshape(-1).detach().to(self.device) for md in per_dicts]
            vecs = [p / (p.norm() + 1e-12) for p in vecs]
            all_vecs = torch.stack(vecs, dim=0)  # [n, d]
            sims = all_vecs @ all_vecs.T         # [n, n]

            # Raw per-key tensors (for weighted average)
            raw = [md[k].detach().to(self.device) for md in per_dicts]

            # For each selected client, update its personalized key by weighted avg over selected clients
            for row_idx, cid in enumerate(selected_ids):
                sim_cid = sims[row_idx]  # [n]
                weight_cid = torch.softmax(sim_cid / float(self.tau), dim=0)  # IMPORTANT: dim=0 for 1D

                # weighted average
                agg = None
                for wj, tj in zip(weight_cid, raw):
                    if agg is None:
                        agg = tj * wj
                    else:
                        agg = agg + tj * wj

                # store on CPU like initialization
                self.client_states[cid][k] = agg.detach().cpu()

    # -----------------------------
    # Training loop: reuse FedAvg's structure (clean)
    # -----------------------------
    def train(self):
        avg_list = []

        for i in range(self.global_rounds + 1):
            self.curr_round = i
            s_t = time.time()

            self.selected_clients = self.select_clients()
            if len(self.selected_clients) == 0:
                continue

            self.send_models()

            if i % self.eval_gap == 0:
                logging.info(f"\n-------------Round number: {i}-------------")
                logging.info("\nEvaluate global model")
                self.evaluate()
                if self.check_early_stop():
                    logging.info('五轮精度波动小于0.0001，退出训练')
                    break
                if i == self.global_rounds:
                    self.evaluate_corruption()

            t_1 = time.time()
            for client in self.selected_clients:
                client.set_curr_round(i)
                client.train()
            t_2 = time.time()

            avg_time = (t_2 - t_1) / max(1, self.num_join_clients)
            avg_list.append(avg_time)
            logging.info(f'Client Avg Time: {avg_time * 1000} ')

            self.receive_models()
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            logging.info('-' * 25 + 'time cost' + '-' * 25 + str(self.Budget[-1]))

            if (i + 1) % self.check_step == 0:
                self.save_check_model(i)

        logging.info(f'mean time:{np.mean(np.array(avg_list))}')
        logging.info(f'var time:{np.mean(np.std(avg_list))}')
        logging.info("\nBest global accuracy.")
        logging.info(max(self.rs_test_acc))
        logging.info("\nAverage time cost per round.")
        if len(self.Budget) > 1:
            logging.info(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.save_results()
        self.save_best_model()
