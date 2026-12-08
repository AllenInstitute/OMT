"""MERFISH / ImageNet copy (``experiments/MERFISH/omt``, ``experiments/ImageNet/omt_src``).

Same names, signatures, defaults and return values as the original
``functions.py`` / ``solver.py`` / ``omt_vis_tools.py``, backed by omtlib.
"""
from ..gauss import *                                        # noqa: F401,F403
from ..gauss import points_transport as _points_transport
from ..gauss import vectorized_eogt_dist as _vectorized_eogt_dist
from ..solver import (gmm_omt as _gmm_omt, gmmomt as _gmmomt,  # noqa: F401
                      gmmomt_vectorized as _gmmomt_vectorized,
                      shallow_gmm as _shallow_gmm, ot_w2 as _ot_w2, ot_sinkh)
from ..vis_tools import plot_ot_map, plot_gmm_ellipses     # noqa: F401
from ..presets import MERFISH_OMT, POINTS_TRANSPORT


def points_transport(x, weights, solver, direction="fwd", n_smp=100):
    """Posterior-sampled Gaussian map (MERFISH copy)."""
    return _points_transport(x, weights, solver, direction=direction, n_smp=n_smp,
                             **POINTS_TRANSPORT['merfish'])


def vectorized_eogt_dist(mu_0, mu_1, sigma_0, sigma_1, eps):
    """Returns ``(dist, 1, 1)`` like the MERFISH copy."""
    return _vectorized_eogt_dist(mu_0, mu_1, sigma_0, sigma_1, eps, cast_real=True, return_plan=True)


def omt(data_source, data_target, n_components=(100, 100), eps_gmm=0.1, eps_w=0.0, method='cvx',
        cov_type='full', reg_covar=1e-6, max_iter=10000, stop_thr=1e-6, random_seed=None,
        verbose=False, vectorize=True, check_outlier=False, reshape_cov=False):
    """Gaussian-mixture OMT, MERFISH copy. Returns ``(omt_w, omt_mu, omt_sigma, solver_dict)``."""
    kw = dict(MERFISH_OMT, vectorize=vectorize, check_outlier=check_outlier)
    return _gmm_omt(data_source, data_target, n_components=n_components, eps_gmm=eps_gmm,
                    eps_w=eps_w, method=method, cov_type=cov_type, reg_covar=reg_covar,
                    max_iter=max_iter, stop_thr=stop_thr, random_seed=random_seed,
                    verbose=verbose, reshape_cov=reshape_cov, **kw)


def gmmomt(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1, eps_w=0.0,
           method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False):
    return _gmmomt(mean_s, mean_t, sigma_s, sigma_t, alpha_s, alpha_t, eps_gmm, eps_w, method,
                   max_iter, stop_thr, verbose, eps_w_max=0.01, cvx_solver='HiGHS',
                   component_params='list')


def gmmomt_vectorized(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1,
                      eps_w=0.0, method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False, n_jobs=8):
    return _gmmomt_vectorized(mean_s, mean_t, sigma_s, sigma_t, alpha_s, alpha_t, eps_gmm, eps_w,
                              method, max_iter, stop_thr, verbose, n_jobs,
                              eps_w_max=0.1, cast_real=True)


def shallow_gmm(x, n_components, covariance_type='full', reg_covar=1e-6, random_state=None, verbose=False):
    return _shallow_gmm(x, n_components, covariance_type=covariance_type, reg_covar=reg_covar,
                        random_state=random_state, verbose=verbose)


def ot_w2(x_source, x_target, data_source, data_target, max_iter=10000, verbose=False):
    """Returns ``(pi, log, cost)``; inputs treated as 1-D, as in the MERFISH copy."""
    return _ot_w2(x_source, x_target, data_source, data_target, max_iter=max_iter,
                  verbose=verbose, flatten=True, return_cost=True)
