"""
Reproducibility utilities for LSTM training.

This module implements rigorous seed control across all stochastic sources
(NumPy, Python random, TensorFlow, environment hash) to ensure that LSTM
training runs can be repeated. 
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

    Parameters
    ----------
    seed : int
        Seed value to use across all random number generators.
    deterministic_ops : bool
        If True, configures TensorFlow to use deterministic GPU operations.
        Note: This may slow down training but ensures bit-exact reproducibility.

    Notes
    -----
    This function controls:
        - Python's built-in ``random`` module
        - NumPy's random number generator
        - TensorFlow's random ops (CPU and GPU)
        - Python hash seed (set via PYTHONHASHSEED)

    For full reproducibility across machines, the same TensorFlow version,
    CUDA version, and cuDNN version must be used.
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
            # Available from TF 2.8+; ensures GPU op determinism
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

    Using a base seed to derive other seeds (rather than arbitrary integers)
    ensures that the entire ensemble experiment is reproducible from a
    single configuration value.

    Parameters
    ----------
    n_seeds : int
        Number of seeds to generate (= ensemble size).
    base_seed : int
        Base seed from which derived seeds are generated.

    Returns
    -------
    list of int
        List of ``n_seeds`` integer seeds.
    """
    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(low=0, high=2**31 - 1, size=n_seeds).tolist()
    return [int(s) for s in seeds]
