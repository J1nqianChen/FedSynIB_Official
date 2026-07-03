#!/usr/bin/env python
"""Minimal training entry for FedSynIB release code.

Supported algorithms: FedAvg, FedBN, Ditto, FDSE, FedSynIB.
Supported DG datasets: Office-Caltech10, PACS, DomainNet-top10.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PFL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SYSTEM_ROOT = os.path.abspath(os.path.dirname(__file__))
FLCORE_ROOT = os.path.join(SYSTEM_ROOT, "flcore")
for path in (REPO_ROOT, PFL_ROOT, SYSTEM_ROOT, FLCORE_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from trainmodel.alexnet_domain import AlexNetDomainNetTop10, AlexNetOffice, AlexNetPACS
from trainmodel.dse_alexnet import DSEAlexNetDomainNet, DSEAlexNetOfficeHome, DSEAlexNetPACS
from trainmodel.models import rearrange_model
from trainmodel.synIB import SynIBWrapper


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def setup_logging(save_path: str) -> None:
    os.makedirs(save_path, exist_ok=True)
    log_path = os.path.join(save_path, "train.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, mode="w", encoding="utf-8")],
    )
    logging.info("Log file: %s", log_path)


def normalize_config(config):
    if not hasattr(config.general, "device_id"):
        config.general.device_id = "0"
    if str(config.general.device).startswith("cuda"):
        device = f"cuda:{config.general.device_id}" if torch.cuda.is_available() else "cpu"
    else:
        device = str(config.general.device)
    config.general.device = device
    config.train.model_str = config.train.model
    if not hasattr(config.general, "save_path"):
        config.general.save_path = "models"
    if not hasattr(config.general, "default_path"):
        config.general.default_path = config.general.save_path
    if not hasattr(config.general, "check_step"):
        config.general.check_step = config.train.global_rounds + 1
    if not hasattr(config.general, "best_model_selection"):
        config.general.best_model_selection = "test"
    if not hasattr(config.train, "participation_mode"):
        config.train.participation_mode = "static"
    if not hasattr(config.train, "parallel_train"):
        config.train.parallel_train = False
    if not hasattr(config.train, "disable_client_parallel"):
        config.train.disable_client_parallel = True
    if not hasattr(config.train, "max_parallel"):
        config.train.max_parallel = 1
    return config


def make_run_dir(config, time_id: int) -> str:
    date = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp = (
        f"{date}_{config.train.model_str}_pr_{config.train.participation_ratio}"
        f"_ls_{config.train.local_epochs}_t{time_id}"
    )
    base = os.path.join(config.general.default_path, config.train.algorithm, config.train.dataset_name, exp)
    os.makedirs(base, exist_ok=True)
    return base


def initialize_model(config):
    dataset = config.train.dataset_name
    model_name = config.train.model
    num_classes = int(config.train.num_classes)
    if config.train.algorithm == "FDSE" and model_name == "alexnet":
        model_name = "dse-alexnet"
        config.train.model_str = model_name

    if model_name == "alexnet":
        if dataset == "Office-Caltech10":
            return AlexNetOffice(num_classes=num_classes).to(config.general.device)
        if dataset == "PACS":
            return AlexNetPACS(num_classes=num_classes).to(config.general.device)
        if dataset == "DomainNet":
            return AlexNetDomainNetTop10(num_classes=num_classes).to(config.general.device)
    if model_name == "dse-alexnet":
        if dataset == "Office-Caltech10":
            return DSEAlexNetOfficeHome(num_classes=num_classes).to(config.general.device)
        if dataset == "PACS":
            return DSEAlexNetPACS(num_classes=num_classes).to(config.general.device)
        if dataset == "DomainNet":
            return DSEAlexNetDomainNet(num_classes=num_classes).to(config.general.device)
    raise ValueError(f"Unsupported model={model_name} dataset={dataset}")


def initialize_server(config, time_id: int, init_model):
    algorithm = config.train.algorithm
    if algorithm == "FedAvg":
        from flcore.servers.serveravg import FedAvg
        return FedAvg(config, time_id, init_model)
    if algorithm == "FedBN":
        from flcore.servers.serverbn import FedBN
        return FedBN(config, time_id, init_model)
    if algorithm == "Ditto":
        from flcore.servers.serverditto import Ditto
        return Ditto(config, time_id, init_model)
    if algorithm == "FDSE":
        from flcore.servers.serverfdse import FDSE
        return FDSE(config, time_id, init_model)
    if algorithm == "FedSynIB":
        from flcore.servers.serversynib import ServerSynIB
        split_model = rearrange_model(init_model)
        synib = SynIBWrapper(split_model=split_model, z_dim=128, num_classes=config.train.num_classes)
        return ServerSynIB(config, time_id, synib)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def run_one(config, time_id: int) -> None:
    seed = int(config.general.seed[time_id]) if hasattr(config.general.seed, "__len__") else int(config.general.seed)
    set_seed(seed)
    config.general.save_path = make_run_dir(config, time_id)
    setup_logging(config.general.save_path)
    logging.info("Config:\n%s", OmegaConf.to_yaml(config))
    init_model = initialize_model(config)
    server = initialize_server(config, time_id, init_model)
    server.train()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to yaml config.")
    parser.add_argument("--algorithm", default=None, help="Override train.algorithm.")
    parser.add_argument("--device", default=None, help="Override general.device, e.g. cuda or cpu.")
    parser.add_argument("--device-id", default=None, help="Override general.device_id.")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    if args.algorithm:
        config.train.algorithm = args.algorithm
    if args.device:
        config.general.device = args.device
    if args.device_id is not None:
        config.general.device_id = str(args.device_id)
    config = normalize_config(config)

    for time_id in range(int(config.general.prev), int(config.general.times)):
        run_one(config.copy(), time_id)


if __name__ == "__main__":
    main()
