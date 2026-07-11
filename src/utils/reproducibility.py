"""
Reproducibility utilities for LSTM training.

This module implements rigorous seed control across all stochastic sources
(NumPy, Python random, TensorFlow, environment hash) to ensure that LSTM
training runs are fully reproducible. This addresses a critical requirement
in machine learning hydrology (Kratzert et al., 2024) and is essential for
peer review and publication.

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import os
import random
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int = 42, deterministic_ops: bool = True) -> None:
    """
    Set seeds across all stochastic sources to ensure reproducibility.

    """
    # Python built-in random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Environment variable for Python hash randomization
    os.environ["PYTHONHASHSEED"] = str(seed)

    # TensorFlow (imported here to avoid import-time side effects)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)

        if deterministic_ops:
            
            try:
                tf.config.experimental.enable_op_determinism()
                logger.info("TensorFlow deterministic ops ENABLED.")
            except AttributeError:
                # Fallback for older TF versions
                os.environ["TF_DETERMINISTIC_OPS"] = "1"
                os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
                logger.info(
                    "TF version does not expose enable_op_determinism; "
                    "set TF_DETERMINISTIC_OPS=1 instead."
                )
    except ImportError:
        logger.warning("TensorFlow not available; skipping TF seed.")

    logger.info(f"Global seed set to {seed}.")


def get_seed_list(n_seeds: int, base_seed: int = 42) -> list[int]:
    """
    Generate a deterministic list of seeds for ensemble training.
    """
    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(low=0, high=2**31 - 1, size=n_seeds).tolist()
    return [int(s) for s in seeds]
