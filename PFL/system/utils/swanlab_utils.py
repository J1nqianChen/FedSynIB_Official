# -*- coding: utf-8 -*-
"""Optional SwanLab integration.

The training code should not depend on SwanLab being installed. These helpers
silently disable SwanLab after a single warning if import/init/log fails.
"""
import logging
from typing import Any, Dict, Optional

from omegaconf import OmegaConf


_swanlab = None
_enabled = False
_warned = False


def _cfg_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return getattr(obj, name, default)


def _warn_once(message: str):
    global _warned
    if not _warned:
        logging.warning(message)
        _warned = True


def init_swanlab(config) -> bool:
    """Initialize SwanLab if `general.swanlab.enabled` is true."""
    global _swanlab, _enabled

    swan_cfg = _cfg_get(config.general, "swanlab", None)
    if not bool(_cfg_get(swan_cfg, "enabled", False)):
        _enabled = False
        return False

    try:
        import swanlab

        _swanlab = swanlab
        project = str(_cfg_get(swan_cfg, "project", "FedSynIB"))
        run_name = _cfg_get(swan_cfg, "run_name", None)
        if run_name is None or str(run_name).strip() == "":
            run_name = (
                f"{config.train.algorithm}_{config.train.dataset_name}_"
                f"{config.train.model_str}"
            )

        init_kwargs: Dict[str, Any] = {
            "project": project,
            "experiment_name": str(run_name),
            "config": OmegaConf.to_container(config, resolve=True),
        }

        workspace = _cfg_get(swan_cfg, "workspace", None)
        if workspace is not None and str(workspace).strip() != "":
            init_kwargs["workspace"] = str(workspace)

        logdir = _cfg_get(swan_cfg, "logdir", None)
        if logdir is not None and str(logdir).strip() != "":
            init_kwargs["logdir"] = str(logdir)

        mode = _cfg_get(swan_cfg, "mode", None)
        if mode is not None and str(mode).strip() != "":
            init_kwargs["mode"] = str(mode)

        _swanlab.init(**init_kwargs)
        _enabled = True
        logging.info(f"SwanLab enabled: project={project}, run_name={run_name}")
        return True
    except Exception as exc:
        _enabled = False
        _warn_once(f"SwanLab disabled because initialization failed: {exc}")
        return False


def log_swanlab(metrics: Dict[str, Any], step: Optional[int] = None):
    if not _enabled or _swanlab is None:
        return
    try:
        clean_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        }
        if len(clean_metrics) == 0:
            return
        if step is None:
            _swanlab.log(clean_metrics)
        else:
            _swanlab.log(clean_metrics, step=int(step))
    except Exception as exc:
        _warn_once(f"SwanLab logging failed and will be skipped: {exc}")


def finish_swanlab():
    global _enabled
    if not _enabled or _swanlab is None:
        return
    try:
        finish = getattr(_swanlab, "finish", None)
        if callable(finish):
            finish()
    except Exception as exc:
        _warn_once(f"SwanLab finish failed: {exc}")
    finally:
        _enabled = False
