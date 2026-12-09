"""Inverse network (Phase 7.2): MLP, SiLU, optional LayerNorm/residual; 3 sigmoid outputs scaled to the
buffer, metal and BSA thickness bounds. NN runs in float32; outputs are cast to float64 before TMM.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from .configs import ONEHOT_DIM, mono_table
from .data import CONT, bounds


def build_model(width: int = 256, depth: int = 4, layernorm: bool = False, residual: bool = False,
                heads: int = 1, seed: int = 0) -> tf.keras.Model:
    """MLP mapping [6 standardised targets + 15 one-hot] -> (heads, 3) unit thicknesses in (0, 1)."""
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((len(CONT) + ONEHOT_DIM,), dtype="float32")
    x = tf.keras.layers.Dense(width, activation="silu")(inp)
    for _ in range(depth - 1):
        h = tf.keras.layers.Dense(width, activation="silu")(x)
        if layernorm:
            h = tf.keras.layers.LayerNormalization()(h)
        x = x + h if residual else h
    out = tf.keras.layers.Dense(3 * heads)(x)
    out = tf.keras.layers.Reshape((heads, 3))(out) if heads > 1 else out
    out = tf.keras.layers.Activation("sigmoid")(out)
    return tf.keras.Model(inp, out)


_B = None


def unit_to_thickness(u: tf.Tensor, cfg: np.ndarray) -> tf.Tensor:
    """(B,3) unit outputs -> (B,3) float64 thicknesses [buffer, metal, top]; 2D top = L x monolayer."""
    b = tf.constant(bounds(), tf.float64)
    u = tf.cast(u, tf.float64)
    d = b[:, 0] + u * (b[:, 1] - b[:, 0])
    mono = tf.constant(mono_table()[np.asarray(cfg)], tf.float64)
    top = tf.where(mono > 0, mono, d[:, 2])
    return tf.stack([d[:, 0], d[:, 1], top], 1)


def thickness_to_unit(d: np.ndarray) -> np.ndarray:
    """Inverse of the scaling (BSA column clipped into range for 2D configs)."""
    b = bounds()
    return np.clip((d - b[:, 0]) / (b[:, 1] - b[:, 0]), 0.0, 1.0)
