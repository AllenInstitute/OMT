"""W2-benchmark Gaussian copy (``experiments/W2benchmark/omt``: functions.py, solver.py).

Same names, signatures, defaults and return values as the original, backed by
omtlib.
"""
from ..gauss import *                                        # noqa: F401,F403
from ..gauss import points_transport as _points_transport
from ..gauss import vectorized_eogt_dist as _vectorized_eogt_dist
from ..solver import (gmm_omt as _gmm_omt, gmmomt as _gmmomt,  # noqa: F401
                      gmmomt_vectorized as _gmmomt_vectorized,
                      shallow_gmm as _shallow_gmm, ot_w2 as _ot_w2, ot_sinkh, combine_gmms)
from ..presets import W2BENCHMARK_GMM, W2BENCHMARK_OMT, POINTS_TRANSPORT


def points_transport(x, weights, solver, direction="fwd", n_smp=100):
    """Posterior-sampled Gaussian map with renormalised posterior (W2-benchmark copy)."""
    return _points_transport(x, weights, solver, direction=direction, n_smp=n_smp,
                             **POINTS_TRANSPORT['w2benchmark'])


def vectorized_eogt_dist(mu_0, mu_1, sigma_0, sigma_1, eps):
    """Returns ``(dist, 1, 1)``; no real cast of the eigenvalues (W2-benchmark copy)."""
    return _vectorized_eogt_dist(mu_0, mu_1, sigma_0, sigma_1, eps, cast_real=False, return_plan=True)


def shallow_gmm(x, n_components, covariance_type='full', max_iter=1000, n_init=5, reg_covar=1e-6,
                random_state=None, verbose=False, combine=False):
    kw = dict(W2BENCHMARK_GMM, n_init=n_init)
    return _shallow_gmm(x, n_components, covariance_type=covariance_type, reg_covar=reg_covar,
                        random_state=random_state, verbose=verbose, max_iter=max_iter,
                        combine=combine, **kw)


def omt(data_source, data_target, n_components=(100, 100), eps_gmm=0.1, eps_w=0.0, method='cvx',
        cov_type='full', reg_covar=1e-6, max_iter=10000, stop_thr=1e-6, random_seed=None,
        verbose=False, vectorize=False, combine=False, check_outlier=True):
    """Gaussian-mixture OMT, W2-benchmark copy. Returns ``(omt_w, omt_mu, omt_sigma, solver_dict)``."""
    kw = dict(W2BENCHMARK_OMT, vectorize=vectorize, combine=combine, check_outlier=check_outlier)
    return _gmm_omt(data_source, data_target, n_components=n_components, eps_gmm=eps_gmm,
                    eps_w=eps_w, method=method, cov_type=cov_type, reg_covar=reg_covar,
                    max_iter=max_iter, stop_thr=stop_thr, random_seed=random_seed,
                    verbose=verbose, gmm_kwargs=dict(W2BENCHMARK_GMM, max_iter=max_iter), **kw)


def gmmomt(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1, eps_w=0.0,
           method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False):
    return _gmmomt(mean_s, mean_t, sigma_s, sigma_t, alpha_s, alpha_t, eps_gmm, eps_w, method,
                   max_iter, stop_thr, verbose, eps_w_max=0.01, cvx_solver='SCS',
                   component_params='zeros')


def gmmomt_vectorized(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1,
                      eps_w=0.0, method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False, n_jobs=8):
    return _gmmomt_vectorized(mean_s, mean_t, sigma_s, sigma_t, alpha_s, alpha_t, eps_gmm, eps_w,
                              method, max_iter, stop_thr, verbose, n_jobs,
                              eps_w_max=0.01, cast_real=False)


def ot_w2(x_source, x_target, data_source, data_target, max_iter=10000, verbose=False):
    """Returns ``(pi, log)``; inputs used as (n, d) point clouds, as in the W2-benchmark copy."""
    return _ot_w2(x_source, x_target, data_source, data_target, max_iter=max_iter,
                  verbose=verbose, flatten=False, return_cost=False)
