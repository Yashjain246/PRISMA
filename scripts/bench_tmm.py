"""Phase 3.4: benchmark TF TMM forward+backward for batch 256 x 801 angles x 2 samples."""
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

from sprint.sampler import sample_designs
from sprint.tmm_np import stack
from sprint.tmm_tf import reflectance, reflectance_xla, reflectance_xla_exp


def bench(fn, n, d, th, reps=10):
    dv = tf.Variable(d)

    @tf.function
    def step():
        with tf.GradientTape() as t:
            R = fn(n, dv, th)
            loss = tf.reduce_sum(R)
        return t.gradient(loss, dv)

    step()
    t0 = time.perf_counter()
    for _ in range(reps):
        step().numpy()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    if len(sys.argv) > 1:
        tf.config.threading.set_intra_op_parallelism_threads(int(sys.argv[1]))
        tf.config.threading.set_inter_op_parallelism_threads(2)
    rng = np.random.default_rng(0)
    D = sample_designs(rng, 256)
    nl, d = D.arrays()
    n = np.concatenate([stack(1.51508, nl, D.n_h), stack(1.51508, nl, D.n_d)])
    d = np.concatenate([d, d])
    th = 60 + np.sort(rng.uniform(0, 0.2, (512, 801)), 1)
    n, th = tf.constant(n), tf.constant(th)
    print(f"threads={sys.argv[1] if len(sys.argv) > 1 else 'default'}  "
          f"graph: {bench(reflectance, n, d, th):.1f} ms   xla: {bench(reflectance_xla, n, d, th):.1f} ms   "
          f"xla+exp: {bench(reflectance_xla_exp, n, d, th):.1f} ms")
    err = np.abs(reflectance_xla_exp(n, d, th).numpy() - reflectance(n, d, th).numpy()).max()
    print(f"max |R_exp - R| = {err:.2e}")


if __name__ == "__main__":
    main()
