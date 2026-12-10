"""Differentiable TensorFlow TMM (p-polarisation), complex128 / float64 throughout (Phase 3).

Same formula and square-root branch rule as :mod:`sprint.tmm_np`. 2x2 matrix products are written
element-wise. Not a Keras layer (Keras does not handle complex dtypes well); a plain ``tf.function``.

Shapes: ``n`` (B, M) complex128 = [prism, layers..., sample]; ``d`` (B, M-2) float64 in nm;
``theta_deg`` (B, A) float64 (or (A,), broadcast). Output R: (B, A) float64.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

C128 = tf.complex128
F64 = tf.float64



def _c(x):
    """Real float64 tensor -> complex128. Same values and gradient (Re of the incoming gradient) as
    tf.cast(x, C128), whose backward pass logs a 'casting complex128 to float64' warning."""
    return tf.complex(x, tf.zeros_like(x))

def _qcos(nj: tf.Tensor, b2: tf.Tensor):
    """Decaying-branch n_j cos(theta_j) and p-admittance q_j; nj (B,1), b2 (B,A)."""
    nc = tf.sqrt(nj * nj - b2)
    # decaying branch Im >= 0; if Im is at rounding level (lossless, propagating) take Re > 0
    im, re = tf.math.imag(nc), tf.math.real(nc)
    tiny = tf.abs(im) <= 1e-13 * tf.abs(nc)
    nc = tf.where(((im < 0) & ~tiny) | (tiny & (re < 0)), -nc, nc)
    # exactly at a layer's critical angle ncos = 0 and s/q = 0/0; 1e-12 gives the correct limit
    nc = tf.where(tf.abs(nc) < 1e-12, tf.constant(1e-12 + 0j, C128), nc)
    return nc, nc / (nj * nj)


def reflectance_core(n: tf.Tensor, d: tf.Tensor, theta_deg: tf.Tensor, wavelength_nm: float = 633.0,
                     use_exp: bool = False):
    """p-polarised reflectance; see module docstring for shapes. Differentiable w.r.t. ``d``.

    ``use_exp``: cos/sin from one complex exp, e = exp(i*phi): cos = (e + 1/e)/2, sin = (e - 1/e)/(2i).
    """
    n = tf.convert_to_tensor(n, C128)
    d = tf.convert_to_tensor(d, F64)
    th = tf.convert_to_tensor(theta_deg, F64) * (np.pi / 180.0)
    if th.shape.rank == 1:
        th = tf.broadcast_to(th[None, :], [tf.shape(n)[0], tf.shape(th)[0]])
    k0 = 2.0 * np.pi / wavelength_nm
    beta = n[:, 0:1] * _c(tf.sin(th))
    b2 = beta * beta
    _, q0 = _qcos(n[:, 0:1], b2)
    one = tf.ones_like(b2)
    zero = tf.zeros_like(b2)
    m11, m12, m21, m22 = one, zero, zero, one
    M = n.shape[1]
    j_imag = tf.constant(1j, C128)
    for j in range(1, M - 1):
        nc, q = _qcos(n[:, j : j + 1], b2)
        phi = _c(k0 * d[:, j - 1 : j]) * nc
        if use_exp:
            e = tf.exp(j_imag * phi)
            ei = 1.0 / e
            c, s = 0.5 * (e + ei), -0.5 * j_imag * (e - ei)
        else:
            c, s = tf.cos(phi), tf.sin(phi)
        a12 = -j_imag * s / q
        a21 = -j_imag * q * s
        m11, m12, m21, m22 = (m11 * c + m12 * a21, m11 * a12 + m12 * c,
                              m21 * c + m22 * a21, m21 * a12 + m22 * c)
    _, qs = _qcos(n[:, M - 1 : M], b2)
    a = (m11 + m12 * qs) * q0
    b = m21 + m22 * qs
    r = (a - b) / (a + b)
    return tf.math.real(r) ** 2 + tf.math.imag(r) ** 2


def _exp_core(n, d, theta_deg, wavelength_nm: float = 633.0):
    return reflectance_core(n, d, theta_deg, wavelength_nm, use_exp=True)


reflectance = tf.function(reflectance_core, reduce_retracing=True)
reflectance_xla = tf.function(reflectance_core, jit_compile=True, reduce_retracing=True)
reflectance_xla_exp = tf.function(_exp_core, jit_compile=True, reduce_retracing=True)


def build_stack(layers_n: tf.Tensor, n_prism: float, n_sample: tf.Tensor) -> tf.Tensor:
    """(B, N+2) complex index array from (B, N) layer indices and (B,) sample indices."""
    layers_n = tf.convert_to_tensor(layers_n, C128)
    B = tf.shape(layers_n)[0]
    pr = tf.fill([B, 1], tf.constant(complex(n_prism), C128))
    ns = _c(tf.reshape(tf.convert_to_tensor(n_sample, F64), [-1, 1]))
    return tf.concat([pr, layers_n, ns], axis=1)
