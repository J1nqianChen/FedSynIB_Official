# -*- coding: utf-8 -*-
"""
FedSynIB server implementation.

Design goals:
- Preserve existing training skeleton (select -> send -> local train -> receive -> aggregate -> eval).
- Keep receive_models() for base bookkeeping, but override aggregation to use ONLY clients' shared snapshots (Phase-1).
- Maintain class prototypes with EMA using clients' accumulated mu_s statistics (same interface as ServerCIB).

"""
import copy
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional, Dict, List

import numpy as np
import torch

from flcore.clients.clientsynib import ClientSynIB
from flcore.servers.serverbase import Server
from utils.data_utils import get_model_size_in_mb, read_client_data


class ServerSynIB(Server):
    def __init__(self, config, times, init_model):
        super().__init__(config, times, init_model)

        # EMA prototypes: p(z|y)=N(mu_y, diag(var_y))
        self.prototype_mu: Optional[torch.Tensor] = None
        self.prototype_logvar: Optional[torch.Tensor] = None  # [C, d], diagonal log-variance
        self.proto_momentum = 0.1

        # numerical stability for var/logvar
        self.proto_var_eps = 1e-4  # clamp_min for variance to avoid log(0)


        algo_cfg = config.algo_hyperparam.FedSynIB
        if algo_cfg is not None:
            self.proto_momentum = float(getattr(algo_cfg, "proto_momentum", self.proto_momentum))
            self.max_p = int(getattr(algo_cfg, "max_p", 0))
        logging.info(f'proto_m: {self.proto_momentum}')
        # Use ClientSynIB
        self.set_clients(config, ClientSynIB)
        self._client_streams = {}



    def _state_size_mb(self, state: Dict[str, torch.Tensor]) -> float:
        nbytes = 0
        for v in state.values():
            if torch.is_tensor(v):
                nbytes += v.numel() * v.element_size()
        return nbytes / (1024 ** 2)



    # -------------------------
    # Send global model + prototypes
    # -------------------------
    def send_models(self):
        for client in self.selected_clients:
            client.set_parameters(self.global_model)
            if hasattr(client, "set_prototypes"):
                # Compatible with both:
                #   set_prototypes(mu)
                #   set_prototypes(mu, logvar)
                try:
                    client.set_prototypes(self.prototype_mu, self.prototype_logvar)
                except TypeError:
                    client.set_prototypes(self.prototype_mu)
                    raise RuntimeError
            else:
                raise RuntimeError('No set_prototypes method existed in ClientSynIB')

            shared_names = getattr(self.global_model, "shared_param_names", None)
            if shared_names is not None:
                gsd = self.global_model.state_dict()
                shared_state = {k: gsd[k] for k in shared_names if k in gsd}
                per_client_mb = self._state_size_mb(shared_state)
                self.communication_cost += per_client_mb
            else:
                # fallback: old behavior
                self.communication_cost += get_model_size_in_mb(self.global_model) * len(self.selected_clients)

    # -------------------------
    # Prototype update (EMA)
    # -------------------------
    # -------------------------
    # Prototype update (EMA): update both mu and logvar (diagonal)
    # -------------------------
    @torch.no_grad()
    def _update_prototypes_from_clients(self):
        """
        Aggregate class-conditional moments from selected clients and update:
          p(z|y) = N(mu_y, diag(var_y))
        using EMA with momentum self.proto_momentum.

        Client is expected to provide:
          class_mu_sum[y]  = sum_i mu_s(x_i) over samples of class y
          class_m2_sum[y]  = sum_i E[z^2 | x_i] = sum_i (mu^2 + var) over samples of class y
          class_count[y]   = number of samples of class y

        Backward compatible:
          if client.get_proto_stats() returns only (class_mu_sum, class_count),
          we will update mu and keep logvar unchanged (or init to 0).
        """
        proto_device = next(self.global_model.parameters()).device
        total_mu_sum: Dict[int, torch.Tensor] = {}
        total_m2_sum: Dict[int, torch.Tensor] = {}
        total_count: Dict[int, int] = {}

        # -------- collect from clients --------
        for client in self.selected_clients:
            if not hasattr(client, "get_proto_stats"):
                continue

            stats = client.get_proto_stats()
            if stats is None:
                continue

            # Compatibility:
            # - new: (class_mu_sum, class_m2_sum, class_count)
            # - old: (class_mu_sum, class_count)
            if isinstance(stats, (tuple, list)) and len(stats) == 3:
                class_mu_sum, class_m2_sum, class_count = stats
            elif isinstance(stats, (tuple, list)) and len(stats) == 2:
                class_mu_sum, class_count = stats
                class_m2_sum = None
            else:
                # unknown format
                continue

            if class_mu_sum is None or len(class_mu_sum) == 0:
                if hasattr(client, "reset_proto_stats"):
                    client.reset_proto_stats()
                continue

            # accumulate sums
            if torch.is_tensor(class_mu_sum):
                counts = class_count.detach().to(proto_device)
                mu_sums = class_mu_sum.detach().to(proto_device, dtype=torch.float32)
                m2_sums = None
                if torch.is_tensor(class_m2_sum):
                    m2_sums = class_m2_sum.detach().to(proto_device, dtype=torch.float32)

                for cls_idx in torch.nonzero(counts > 0, as_tuple=False).flatten().tolist():
                    cls_idx = int(cls_idx)
                    cnt = int(counts[cls_idx].item())
                    if cnt <= 0:
                        continue

                    if cls_idx not in total_mu_sum:
                        total_mu_sum[cls_idx] = mu_sums[cls_idx].clone()
                        total_count[cls_idx] = cnt
                    else:
                        total_mu_sum[cls_idx] += mu_sums[cls_idx]
                        total_count[cls_idx] += cnt

                    if m2_sums is not None:
                        if cls_idx not in total_m2_sum:
                            total_m2_sum[cls_idx] = m2_sums[cls_idx].clone()
                        else:
                            total_m2_sum[cls_idx] += m2_sums[cls_idx]
            else:
                for cls_idx, mu_sum in class_mu_sum.items():
                    cls_idx = int(cls_idx)
                    cnt = int(class_count.get(cls_idx, 0))
                    if cnt <= 0:
                        continue

                    mu_sum_dev = mu_sum.detach().to(proto_device, dtype=torch.float32)
                    if cls_idx not in total_mu_sum:
                        total_mu_sum[cls_idx] = mu_sum_dev.clone()
                        total_count[cls_idx] = cnt
                    else:
                        total_mu_sum[cls_idx] += mu_sum_dev
                        total_count[cls_idx] += cnt

                # accumulate second moments if provided
                if class_m2_sum is not None:
                    for cls_idx, m2_sum in class_m2_sum.items():
                        cls_idx = int(cls_idx)
                        cnt = int(class_count.get(cls_idx, 0))
                        if cnt <= 0:
                            continue
                        m2_sum_dev = m2_sum.detach().to(proto_device, dtype=torch.float32)
                        if cls_idx not in total_m2_sum:
                            total_m2_sum[cls_idx] = m2_sum_dev.clone()
                        else:
                            total_m2_sum[cls_idx] += m2_sum_dev

            if hasattr(client, "reset_proto_stats"):
                client.reset_proto_stats()

        if len(total_mu_sum) == 0:
            return

        # infer latent dim
        example_mu = next(iter(total_mu_sum.values()))
        latent_dim = int(example_mu.shape[-1])

        # init prototypes if needed
        if self.prototype_mu is None:
            self.prototype_mu = torch.zeros(self.num_classes, latent_dim, dtype=torch.float32, device=proto_device)
        if self.prototype_logvar is None:
            # init var=1 => logvar=0
            self.prototype_logvar = torch.zeros(self.num_classes, latent_dim, dtype=torch.float32, device=proto_device)

        self.prototype_mu = self.prototype_mu.detach().to(proto_device, dtype=torch.float32)
        self.prototype_logvar = self.prototype_logvar.detach().to(proto_device, dtype=torch.float32)

        m = float(self.proto_momentum)
        eps = float(getattr(self, "proto_var_eps", 1e-4))

        for cls in range(self.num_classes):
            if cls not in total_mu_sum:
                continue
            cnt = int(total_count.get(cls, 0))
            if cnt <= 0:
                continue

            batch_mu = total_mu_sum[cls] / float(cnt)

            # If we have second moments, update logvar; otherwise keep it
            if cls in total_m2_sum:
                batch_e2 = total_m2_sum[cls] / float(cnt)  # E[z^2]
                batch_var = (batch_e2 - batch_mu * batch_mu).clamp_min(eps)
                batch_logvar = torch.log(batch_var)
                self.prototype_logvar[cls] = (1.0 - m) * self.prototype_logvar[cls] + m * batch_logvar

            self.prototype_mu[cls] = (1.0 - m) * self.prototype_mu[cls] + m * batch_mu

    # -------------------------
    # Aggregation: ONLY shared snapshots (Phase-1)
    # -------------------------
    @torch.no_grad()
    def aggregate_parameters(self):
        shared_names = getattr(self.global_model, "shared_param_names", None)
        if shared_names is None:
            raise RuntimeError("Global model must define `shared_param_names` (state_dict keys) for SynIB aggregation.")
        agg_device = next(self.global_model.parameters()).device

        # collect client shared snapshots + weights
        states: List[Dict[str, torch.Tensor]] = []
        weights: List[float] = []
        for c in self.selected_clients:
            st = c.get_shared_state_to_upload()
            states.append(st)
            weights.append(float(getattr(c, "train_samples", 1)))

        tot = sum(weights) + 1e-12
        weights = [w / tot for w in weights]

        # init accumulator in fp32 on the model device
        agg: Dict[str, torch.Tensor] = {}
        for name in shared_names:
            for st in states:
                if name in st:
                    agg[name] = torch.zeros_like(st[name], dtype=torch.float32, device=agg_device)
                    break

        for w, st in zip(weights, states):
            for name in shared_names:
                if name not in st:
                    continue
                agg[name] += w * st[name].to(device=agg_device, dtype=torch.float32)

        # write back
        gstate = self.global_model.state_dict()
        for name in shared_names:
            if name in agg and name in gstate:
                gstate[name].copy_(agg[name].to(gstate[name].device, dtype=gstate[name].dtype))
        self.global_model.load_state_dict(gstate)

    # -------------------------
    # receive_models: keep base bookkeeping, then update prototypes
    # -------------------------
    def receive_models(self):
        # Keep base receive_models for any bookkeeping (uploaded weights, etc.)
        super().receive_models()
        self._update_prototypes_from_clients()

    @torch.no_grad()
    def _init_unseen_personalized_branch(self, client):
        personalized_names = getattr(client.model, "personalized_param_names", [])
        if not personalized_names or len(self.clients) == 0:
            return

        avg_state = {}
        for name in personalized_names:
            tensors = []
            for src_client in self.clients:
                src_state = src_client.model.state_dict()
                if name in src_state and torch.is_tensor(src_state[name]) and src_state[name].is_floating_point():
                    tensors.append(src_state[name].detach().cpu().float())
            if len(tensors) > 0:
                avg_state[name] = torch.stack(tensors, dim=0).mean(dim=0)

        if len(avg_state) == 0:
            return

        target_state = client.model.state_dict()
        for name, value in avg_state.items():
            if name in target_state:
                target_state[name].copy_(value.to(dtype=target_state[name].dtype, device=target_state[name].device))
        client.model.load_state_dict(target_state, strict=False)

    @torch.no_grad()
    def _init_unseen_bn_from_sources(self, client):
        if len(self.clients) == 0:
            return

        bn_types = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)
        bn_keys = set()
        for module_name, module in client.model.named_modules():
            if not isinstance(module, bn_types):
                continue
            prefix = f"{module_name}." if module_name else ""
            for param_name, _ in module.named_parameters(recurse=False):
                bn_keys.add(prefix + param_name)
            for buffer_name, _ in module.named_buffers(recurse=False):
                bn_keys.add(prefix + buffer_name)

        if len(bn_keys) == 0:
            return

        target_state = client.model.state_dict()
        source_states = [src_client.model.state_dict() for src_client in self.clients]
        updated = {}
        for name in bn_keys:
            if name not in target_state:
                continue
            tensors = [
                src_state[name].detach().cpu()
                for src_state in source_states
                if name in src_state and torch.is_tensor(src_state[name])
            ]
            if len(tensors) == 0:
                continue
            if tensors[0].is_floating_point():
                updated[name] = torch.stack(tensors, dim=0).mean(dim=0)
            else:
                updated[name] = torch.stack(tensors, dim=0).max(dim=0).values

        for name, value in updated.items():
            target_state[name].copy_(value.to(dtype=target_state[name].dtype, device=target_state[name].device))
        client.model.load_state_dict(target_state, strict=False)

    def prepare_leave_one_unseen_client(self, client):
        client.set_parameters(self.global_model)
        client.model.to(client.device)
        client.set_prototypes(self.prototype_mu, self.prototype_logvar)
        self._init_unseen_bn_from_sources(client)
        client.model.to(client.device)
        client.adapt_global_branch_bn_buffers()
        client.p_model = copy.deepcopy(client.model)
        client.p_model.to(client.device)
        logging.info("FedSynIB leave-one evaluation uses target-BN-adapted global s_only branch.")

    # -------------------------
    # Training loop (mirrors ServerCIB)
    # -------------------------
    def train(self):
        logging.info("Start training FedSynIB...")
        for round_idx in range(self.global_rounds):
            t_round0 = time.time()
            self.curr_round = round_idx
            logging.info(f"\n--- Global Round {round_idx} ---")

            # 1) select clients
            t0 = time.time()
            self.selected_clients = self.select_clients()
            self.participate_clients.append([c.id for c in self.selected_clients])
            for client in self.selected_clients:
                client.set_curr_round(round_idx)
            t1 = time.time()
            logging.info(f"[TIME] select_clients: {(t1 - t0):.2f}s  (n={len(self.selected_clients)})")

            # 2) send models + prototypes
            t0 = time.time()
            self.send_models()
            t1 = time.time()
            logging.info(f"[TIME] send_models: {(t1 - t0):.2f}s")

            # 3) evaluate
            if (round_idx + 1) % self.eval_gap == 0 and round_idx != 0:
                t0 = time.time()
                self.evaluate()
                t1 = time.time()
                logging.info(f"[TIME] evaluate: {(t1 - t0):.2f}s")

            # 4) local train (two-phase inside client.train)
            t0 = time.time()
            per_client_times = []
            for client in self.selected_clients:
                tc0 = time.time()
                client.train()
                per_client_times.append(time.time() - tc0)
            t1 = time.time()

            if len(per_client_times) > 0:
                mean_t = sum(per_client_times) / len(per_client_times)
                max_t = max(per_client_times)
                # 只打印最慢的一个，帮助定位“拖后腿 client”
                slow_idx = int(max(range(len(per_client_times)), key=lambda i: per_client_times[i]))
                slow_id = self.selected_clients[slow_idx].id
                logging.info(
                    f"[TIME] local_train_total: {(t1 - t0):.2f}s | "
                    f"per_client_mean: {mean_t:.2f}s | "
                    f"per_client_max: {max_t:.2f}s (client_id={slow_id})"
                )
            else:
                logging.info(f"[TIME] local_train_total: {(t1 - t0):.2f}s (no clients)")

            # 5) receive bookkeeping + update prototypes
            t0 = time.time()
            self.receive_models()
            t1 = time.time()
            logging.info(f"[TIME] receive_models: {(t1 - t0):.2f}s")

            # 6) aggregate ONLY shared snapshots (Phase-1)
            t0 = time.time()
            self.aggregate_parameters()
            t1 = time.time()
            logging.info(f"[TIME] aggregate_parameters: {(t1 - t0):.2f}s")

            # round total
            t_round1 = time.time()
            logging.info(f"[TIME] round_total: {(t_round1 - t_round0):.2f}s")

            if (round_idx + 1) % self.check_step == 0:
                if self.check_early_stop():
                    logging.info("Early stopping triggered by FedSynIB.")
                    break

        self.save_results()
        self.save_best_model()
        logging.info("FedSynIB training finished.")

    def evaluate(self, acc=None, loss=None):
        if self.dg_flag and self.dg_leave_one:
            return self.evaluate_leave_one_unseen(acc=acc, loss=loss)

        stats_test = self.test_metrics()
        test_acc = sum(stats_test[2]) * 1.0 / sum(stats_test[1])
        stats_val = self.test_metrics(use_val=True)
        val_acc = sum(stats_val[2]) * 1.0 / sum(stats_val[1])
        stats_train = self.train_metrics()

        if self._is_better_best_model(val_acc, test_acc):
            self.best_val_acc = val_acc
            self.best_test_acc = test_acc
            self.best_round = self.curr_round
            self.save_snapshot()

            # self.best_model = copy.deepcopy(self.global_model)
            time_save_before = time.time()
            # dill.

        # Unimplemented Function
        # if test_acc > self.early_stop_acc:
        #     logging.info(f'Current Communication Cost:{self.communication_cost}')
        #     exit(1)
        train_loss = sum(stats_train[2]) * 1.0 / sum(stats_train[1])
        accs = [a / n for a, n in zip(stats_test[2], stats_test[1])]
        aucs = [a / n for a, n in zip(stats_test[3], stats_test[1])]

        if acc is None:
            self.rs_val_acc.append(val_acc)
            self.rs_test_acc.append(test_acc)
        else:
            acc.append(val_acc)

        if loss is None:
            self.rs_train_loss.append(train_loss)
        else:
            loss.append(train_loss)

        logging.info("Averaged Train Loss: {:.4f}".format(train_loss))
        logging.info("Averaged Validation Accurancy: {:.4f}".format(val_acc))
        logging.info("Averaged Test Accurancy: {:.4f}".format(test_acc))
        # self.logging.info_(test_acc, train_acc, train_loss)
        logging.info("Std Test Accurancy: {:.4f}".format(np.std(accs)))
        # logging.info("Std Test AUC: {:.4f}".format(np.std(aucs)))
        self._log_swanlab_metrics({
            "train_loss": train_loss,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "std_test_acc": float(np.std(accs)),
            "best_val_acc": self.best_val_acc,
            "best_test_acc": self.best_test_acc,
        })

        if self.attack_flag:
            if self.attack_strategy == 'backdoor_pattern':
                stats_backdoor = self.test_metrics(backdoor_evaluate=True)
                test_backdoor_acc = sum(stats_backdoor[2]) * 1.0 / sum(stats_backdoor[1])
                logging.info("Backdoor Test Accurancy: {:.4f}".format(test_backdoor_acc))


    def train_p(self):
        if getattr(self, "disable_client_parallel", False):
            logging.info("FedSynIB client-level parallelism is explicitly disabled; using serial train().")
            return self.train()

        logging.info("Start training FedSynIB...")

        try:
            max_parallel = self.max_p
        except Exception:
            max_parallel = 2

        for round_idx in range(self.global_rounds):
            t_round0 = time.time()
            self.curr_round = round_idx
            logging.info(f"\n--- Global Round {round_idx} ---")

            # 1) select clients
            t0 = time.time()
            self.selected_clients = self.select_clients()
            self.participate_clients.append([c.id for c in self.selected_clients])
            for client in self.selected_clients:
                client.set_curr_round(round_idx)
            t1 = time.time()
            logging.info(f"[TIME] select_clients: {(t1 - t0):.2f}s  (n={len(self.selected_clients)})")

            # 2) send models + prototypes
            t0 = time.time()
            self.send_models()
            t1 = time.time()
            logging.info(f"[TIME] send_models: {(t1 - t0):.2f}s")


            # 4) local train (parallel on SINGLE GPU, group barrier)
            t0 = time.time()
            per_client_times = []
            per_client_errors = []

            def _train_one_client(c):
                # 每个线程里设置 device（避免某些代码依赖当前 device）
                if torch.cuda.is_available():
                    torch.cuda.set_device(0)
                tc0 = time.time()

                # 可选：给每个线程一个独立 CUDA stream（不保证更快，但符合“并行”诉求）
                if torch.cuda.is_available():
                    stream = self._client_streams.get(c.id)
                    if stream is None:
                        stream = torch.cuda.Stream()
                        self._client_streams[c.id] = stream

                    tc0 = time.time()
                    with torch.cuda.stream(stream):
                        c.train()

                else:
                    c.train()

                return c.id, (time.time() - tc0)

            n = len(self.selected_clients)
            if n == 0:
                logging.info("[TIME] local_train_total: 0.00s (no clients)")
            else:
                # 分组：每组最多 max_parallel 个 client；组外阻塞
                group_size = max(1, min(max_parallel, n))
                for s in range(0, n, group_size):
                    group = self.selected_clients[s:s + group_size]
                    with ThreadPoolExecutor(max_workers=len(group)) as ex:
                        futures = {ex.submit(_train_one_client, c): c for c in group}
                        for fu in as_completed(futures):
                            c = futures[fu]
                            try:
                                cid, dt = fu.result()
                                per_client_times.append((cid, dt))
                            except Exception as e:
                                per_client_errors.append((c.id, repr(e)))

                    # 组外 barrier：这一组结束后再进入下一组
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                t1 = time.time()

                if per_client_errors:
                    logging.error(f"[ERROR] local_train had {len(per_client_errors)} failures.")
                    for cid, err in per_client_errors[:5]:
                        logging.error(f"[ERROR] client_id={cid} err={err}")
                    # 这里你可以选择 raise，让训练直接停
                    raise RuntimeError(f"Parallel local_train failed: {per_client_errors[0]}")

                # 统计耗时
                times_only = [dt for _, dt in per_client_times]
                mean_t = sum(times_only) / len(times_only)
                max_t = max(times_only)
                slow_cid = max(per_client_times, key=lambda x: x[1])[0]
                logging.info(
                    f"[TIME] local_train_total: {(t1 - t0):.2f}s | "
                    f"per_client_mean: {mean_t:.2f}s | "
                    f"per_client_max: {max_t:.2f}s (client_id={slow_cid}) | "
                    f"parallel={group_size}"
                )

            # 5) receive bookkeeping + update prototypes
            t0 = time.time()
            self.receive_models()
            t1 = time.time()
            logging.info(f"[TIME] receive_models: {(t1 - t0):.2f}s")

            # 6) aggregate ONLY shared snapshots (Phase-1)
            t0 = time.time()
            self.aggregate_parameters()
            t1 = time.time()
            logging.info(f"[TIME] aggregate_parameters: {(t1 - t0):.2f}s")

            # round total
            t_round1 = time.time()
            logging.info(f"[TIME] round_total: {(t_round1 - t_round0):.2f}s")

            if (round_idx + 1) % self.check_step == 0:
                if self.check_early_stop():
                    logging.info("Early stopping triggered by FedSynIB.")
                    break


            # 3) evaluate
            if (round_idx + 1) % self.eval_gap == 0 and round_idx != 0:
                t0 = time.time()
                self.evaluate()
                t1 = time.time()
                logging.info(f"[TIME] evaluate: {(t1 - t0):.2f}s")

        self.save_results()
        self.save_best_model()
        idx_best = np.argmax(self.rs_val_acc)
        logging.info('\nBEST ACC VIA VAL:')
        logging.info(self.rs_test_acc[idx_best])
        logging.info('\nBEST TEST ACC:')
        logging.info(max(self.rs_test_acc))
        logging.info("FedSynIB training finished.")
