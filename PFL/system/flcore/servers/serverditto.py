import time

import numpy as np
import logging

import torch

from flcore.clients.clientditto import clientDitto
from flcore.servers.serverbase import Server
import logging
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed


class Ditto(Server):
    def __init__(self, config, times, init_model):
        super().__init__(config, times, init_model)

        self.set_clients(config, clientDitto)

        logging.info(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        logging.info("Finished creating server and clients.")



        # self.load_model()
        self.Budget = []

    def train(self):
        avg_list = []
        for i in range(self.global_rounds + 1):
            self.curr_round = i
            s_t = time.time()
            self.selected_clients = self.select_clients()
            if len(self.selected_clients) == 0:
                continue
            self.send_models()

            if i % self.eval_gap == 0 and not (self.dg_flag and self.dg_leave_one):
                logging.info(f"\n-------------Round number: {i}-------------")
                logging.info("\nEvaluate global model")
                self.evaluate()
                if self.check_early_stop():
                    logging.info('五轮精度波动小于0.0001，退出训练')
                    break
            t_1 = time.time()
            if not self.parallel_train:
                for client in self.selected_clients:
                    client.ptrain()
                    client.train()
            else:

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
                            c.ptrain()
                            c.train()

                    else:
                        c.ptrain()
                        c.train()

                    return c.id, (time.time() - tc0)

                n = len(self.selected_clients)
                if n == 0:
                    logging.info("[TIME] local_train_total: 0.00s (no clients)")
                else:
                    # 分组：每组最多 max_parallel 个 client；组外阻塞
                    group_size = max(1, min(self.max_p, n))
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

            t_2 = time.time()
            avg_time = (t_2 - t_1) / self.num_join_clients
            logging.info(avg_time * 1000)
            avg_list.append(avg_time * 1000)
            # threads = [Thread(target=client.train)
            #            for client in self.selected_clients]
            # [t.start() for t in threads]
            # [t.join() for t in threads]

            self.receive_models()
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            logging.info('-' * 25 + 'time cost' + '-' * 25 + str(self.Budget[-1]))

        if self.dg_flag and self.dg_leave_one:
            logging.info("\n-------------Final leave-one-domain evaluation-------------")
            self.selected_clients = list(self.clients)
            self.evaluate()
        logging.info(f'mean time:{np.mean(np.array(avg_list))}')
        logging.info(f'var time:{np.mean(np.std(avg_list))}')
        logging.info("\nBest global accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        logging.info(max(self.rs_test_acc))
        logging.info("\nAverage time cost per round.")
        logging.info(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self.evaluate_corruption()
        self.save_results()
        self.save_global_model()
