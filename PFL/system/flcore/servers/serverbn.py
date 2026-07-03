import logging
import time

from flcore.clients.clientbn import clientBN
from flcore.servers.serverbase import Server


class FedBN(Server):
    def __init__(self, config, times, init_model):
        super().__init__(config, times, init_model)

        # select slow clients
        self.set_clients(config, clientBN)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []

        self.leave_one_bn_reset = getattr(config.algo_hyperparam.FedBN, 'leave_one_reset_bn', False)
        self.leave_one_bn_reset = getattr(self.leave_one_bn_reset, 'value', self.leave_one_bn_reset)

    def prepare_leave_one_unseen_client(self, client):
        super().prepare_leave_one_unseen_client(client)
        client.bn_adapt(reset_running_stats=bool(self.leave_one_bn_reset))

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i%self.eval_gap == 0:
                logging.info(f"\n-------------Round number: {i}-------------")
                logging.info("\nEvaluate personalized models")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            # threads = [Thread(target=client.train)
            #            for client in self.selected_clients]
            # [t.start() for t in threads]
            # [t.join() for t in threads]

            self.receive_models()
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            logging.info('-'*25, 'time cost', '-'*25, self.Budget[-1])


        print("\nBest accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()
