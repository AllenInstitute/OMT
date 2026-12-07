#!/usr/bin/env python3
"""
OMT (exponential components, p = q = 1) on the W2 benchmark Mix3toMix10.

Same experiment as ``omt/src/omt_exp_w2.py``, run with the unified ``omtlib``
package instead of the ``omt/src`` modules. The defaults reproduce the original
script: eps_1 = eps_2 = 0.01, CVX solver, K0 = 10, K1 = 50, diagonal scales,
d in {2, 16, 64, 128, 256}, 10 repetitions, and 9 noise / dropout settings.

New options:
  --device cuda   EM fit, cost matrix and map on the GPU (default: CPU, as the
                  original script)
  --dims, --reps, --n-samples, --test-smp, --n-iter-em, --settings
                  smaller runs (e.g. quick checks)
  --benchmarks-dir
                  overrides benchmarks_dir in config.toml

Usage (from experiments/W2benchmark):
    PYTHONPATH=. python scripts/omt_exp.py
    PYTHONPATH=. python scripts/omt_exp.py --device cuda --dims 2 16 --reps 1
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import pickle
import tracemalloc

import numpy as np
import torch
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from ott.tools import sinkhorn_divergence
from ott.geometry import pointcloud

from config import PATHS  # experiments/W2benchmark/config.toml (+ config.local.toml)
import src.map_benchmark as mbm
from src.metrics import L2_UVP_cost

from omtlib import omt, points_transport, transport_cost, compute_mmd  # unified OMT package (src/omtlib)

NOISE_SETTINGS = [(0., 0.), (.1, 0.), (.25, 0.), (.5, 0.), (1., 0.),
                  (0., 0.05), (0., .1), (0., .25), (0., .5)]


@jax.jit
def sinkhorn_loss(x: jnp.ndarray, y: jnp.ndarray, epsilon: float = 0.01) -> float:
    """Computes transport between (x, a) and (y, b) via Sinkhorn algorithm."""
    a = jnp.ones(len(x)) / len(x)
    b = jnp.ones(len(y)) / len(y)
    sdiv, _ = sinkhorn_divergence.sinkhorn_divergence(
        pointcloud.PointCloud, x, y, epsilon=epsilon, a=a, b=b
    )
    return sdiv


def sinkh_div(x, y, batch_size, epsilon=0.01):
    cost = []
    for i in range(0, x.shape[0], batch_size):
        end_idx = min(i + batch_size, x.shape[0])
        cost.append(sinkhorn_loss(x[i:end_idx], y[i:end_idx], epsilon=epsilon))
    return np.mean(cost)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None, help="cpu (default), cuda, cuda:<i> or auto")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device of the benchmark samplers")
    p.add_argument("--dims", type=int, nargs="+", default=[2, 16, 64, 128, 256])
    p.add_argument("--n-samples", type=int, nargs="+", default=[10000, 20000, 30000, 50000, 50000],
                   help="training samples per dimension (one value, or one per --dims entry)")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--test-smp", type=int, default=10000)
    p.add_argument("--K", type=int, nargs=2, default=[10, 50], metavar=("K0", "K1"))
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--max-iter", type=int, default=int(1e6))
    p.add_argument("--stop-thr", type=float, default=1e-8)
    p.add_argument("--n-iter-em", type=int, default=1000)
    p.add_argument("--settings", type=int, nargs="+", default=list(range(len(NOISE_SETTINGS))),
                   help=f"indices into the (noise, dropout) grid {NOISE_SETTINGS}")
    p.add_argument("--benchmarks-dir", default=None)
    p.add_argument("--results-dir", default=PATHS["results_dir"])
    return p.parse_args()


def main():
    args = parse_args()
    if args.benchmarks_dir:
        mbm.BENCHMARKS_DIR = args.benchmarks_dir
    gpu = args.gpu
    torch.cuda.set_device(gpu)

    eps, (K0, K1) = args.eps, args.K
    benchmark_name = 'Mix3toMix10'
    n_samples_per_dim = (args.n_samples * len(args.dims))[:len(args.dims)] if len(args.n_samples) == 1 \
        else args.n_samples
    reports = []

    for rep in range(args.reps):
        for d, n_samples in zip(args.dims, n_samples_per_dim):
            for noise_scale, p_drop_out in (NOISE_SETTINGS[i] for i in args.settings):
                exp_name = (f'{benchmark_name}_EPSILON_{eps}_MOT_EXP_DIM_{d}_Epoch_{args.max_iter}_{K0}_{K1}'
                            f'_run_{rep}_numSmp_{n_samples}_noise_Gauss_{noise_scale}_p_drop_{p_drop_out}')
                save_path = f'{args.results_dir}/gmmot/{exp_name}'
                os.makedirs(save_path, exist_ok=True)
                print(f"Running {rep} for dim {d}")
                tracemalloc.start()
                benchmark = mbm.Mix3ToMix10Benchmark(d)

                x_noise = torch.randn(n_samples, d) * noise_scale**2
                y_noise = torch.randn(n_samples, d) * noise_scale**2
                X_train = benchmark.input_sampler.sample(n_samples) + x_noise.cuda(gpu)
                Y_train = benchmark.output_sampler.sample(n_samples) + y_noise.cuda(gpu)
                X_train = F.dropout(X_train, p=p_drop_out, training=True)
                Y_train = F.dropout(Y_train, p=p_drop_out, training=True)
                X_train_ = X_train.cpu().detach().numpy()
                Y_train_ = Y_train.cpu().detach().numpy()

                omt_w, solver_dict = omt(
                            data_source=X_train_,
                            data_target=Y_train_,
                            n_components=(K0, K1),
                            eps_gmm=eps,
                            eps_w=eps,
                            method='cvx',
                            fitting_mode_source='exp',
                            fitting_mode_target='exp',
                            cov_type='diag',
                            max_iter=args.max_iter,
                            n_iter_em=args.n_iter_em,
                            stop_thr=args.stop_thr,
                            verbose=True,
                            device=args.device,
                        )

                _, cpu_peak = tracemalloc.get_traced_memory()
                gpu_peak = torch.cuda.max_memory_allocated()
                tracemalloc.stop()
                print(f"Memory Peak after OMT fitting: CPU {cpu_peak / 1024**2} MB, GPU {gpu_peak / 1024**2} MB")

                X_test = benchmark.input_sampler.sample(args.test_smp)
                X_test.requires_grad_(True)
                Y_test = benchmark.map_fwd(X_test, nograd=True)
                Y_test_noise = benchmark.map_fwd(X_test, nograd=True)
                X_test_ = X_test.cpu().detach().numpy()
                Y_test_ = Y_test.cpu().detach().numpy()

                y_ = points_transport(X_test_, omt_w, solver_dict, device=args.device)

                print('Calculating metrics...')
                X_push = torch.tensor(y_, dtype=torch.float32).cuda(gpu)
                mmd_T = compute_mmd(X=Y_test_, Y=y_) * 100
                mmd_T_noise = compute_mmd(X=Y_test_, Y=y_) * 100
                L2_T = np.mean(np.linalg.norm(Y_test_ - y_, ord=2, axis=1))
                L2_T_noise = np.mean(np.linalg.norm(Y_test_ - y_, ord=2, axis=1))
                trans_cost = transport_cost(solver_dict, omt_w)
                L2_UVP, cos_sim = L2_UVP_cost(benchmark, X_test, Y_test, X_push)
                L2_UVP_noise, cos_sim_noise = L2_UVP_cost(benchmark, X_test, Y_test_noise, X_push)
                dist = sinkh_div(y_, Y_test_, batch_size=1024, epsilon=0.001)
                dist_noise = sinkh_div(y_, Y_test_, batch_size=1024, epsilon=0.001)
                print(f"Costs for noise scale {noise_scale} and dropout {p_drop_out}: {mmd_T}, {L2_T}, {L2_UVP}, {dist}")

                with open(f'{save_path}/omt_solver.pkl', 'wb') as pkl_file:
                    pickle.dump({'solver': solver_dict, 'omt_w': omt_w}, pkl_file)

                final_metrics = {
                                'mmd': [mmd_T, 0],
                                'mmd_noise': mmd_T_noise,
                                'mmd_inv': [0, 0],
                                'cost': trans_cost,
                                'sinkh_div_baseline': 0.,
                                'sinkh_div_trans': 0.,
                                'sinkh_div_y': [dist, 0],
                                'sinkh_div_y_noise': dist_noise,
                                'sinkh_div_x': [0, 0],
                                'L2_dist': [L2_T, 0],
                                'L2_dist_inv': [0, 0],
                                'L2_dist_noise': L2_T_noise,
                                'L2_UVP': [L2_UVP, 0],
                                'L2_UVP_noise': L2_UVP_noise,
                                'L2_UVP_inv': [0, 0],
                                'cos': [cos_sim, 0],
                                'cos_noise': cos_sim_noise,
                                'cos_inv': [0, 0],
                                'num_iter': solver_dict['n_total_iter'],
                                'time': solver_dict['time'],
                                'cpu_memory_peak_MB': cpu_peak / 1024**2,
                                'gpu_memory_peak_MB': gpu_peak / 1024**2,
                                'device': solver_dict['device'],
                                }
                np.save(f'{save_path}/metrics.npy', final_metrics)
                reports.append(dict(rep=rep, dim=d, noise=noise_scale, dropout=p_drop_out, **final_metrics))
    return reports


if __name__ == "__main__":
    main()
