"""Feasibility penalties (Phase 4.5). Each term is non-negative and differentiable w.r.t. thicknesses.

* ``shallow``  : relu(R_min − 0.1)                         (professor's R_min ≤ 0.1 rule)
* ``position`` : relu(θ_c + 0.05° − θ_res) + relu(θ_res − 85°), healthy and diseased (degrees)
* ``second``   : relu(depth₂ − 0.5·depth₁), depth₂ = 1 − R(θ₂) at the deepest other coarse minimum
  (location without gradient, value differentiable), depth₁ = 1 − R_min.
"""
from __future__ import annotations

import tensorflow as tf

from .settings import physics


def penalties(m: dict[str, tf.Tensor]) -> dict[str, tf.Tensor]:
    """Per-design penalty terms (B,) from the output of :func:`sprint.metrics_tf.evaluate_tf`."""
    v = physics()["validity"]
    relu = tf.nn.relu
    margin, tmax = v["theta_c_margin_deg"], v["theta_max_deg"]
    shallow = relu(m["R_min"] - v["rmin_max"])
    position = (relu(m["theta_c"] + margin - m["theta_res"]) + relu(m["theta_res"] - tmax)
                + relu(m["theta_c_d"] + margin - m["theta_res_d"]) + relu(m["theta_res_d"] - tmax))
    second = relu((1.0 - m["R2"]) - v["second_dip_ratio"] * (1.0 - m["R_min"]))
    return dict(shallow=shallow, position=position, second=second)
