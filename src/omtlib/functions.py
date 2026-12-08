"""
Unified OMT component functions: Gaussian and exponential families, CPU and GPU.

This module is the single entry point for the component-level computations
used by the solvers. The implementations live in three backend modules:

* :mod:`omtlib.gauss`   -- Gaussian components: closed-form entropic OT between
  Gaussians (``eogt``, ``vectorized_eogt_dist``, ``compute_distance_diagonal``),
  Gaussian maps (``points_transport``, ``dynamic_points_transport``), sampling and
  MMD. NumPy, plus PyTorch for the large diagonal helpers.
* :mod:`omtlib.exp_cpu` -- factorised asymmetric-Laplace ("Exp") and Gaussian-like
  components: EM fitting, closed-form W2 costs, quantile maps (NumPy).
* :mod:`omtlib.exp_gpu` -- PyTorch versions of the EM fit, the cost matrix and
  the map. Imported lazily, so the package works without a GPU (or torch).

The dispatching functions below (``exp_fitting``, ``vectorized_W2_cost_matrix``,
``mixture_points_transport``, ``points_transport``) take a ``device`` argument:
``None``/``'cpu'`` runs the CPU version (the default, identical to the original
code); ``'cuda'``, ``'cuda:<i>'``, ``'auto'`` or a ``torch.device`` runs the GPU
version where one exists.
"""
import numpy as np

from .utils import resolve_device, is_cuda

# --- Gaussian components ------------------------------------------------------
from .gauss import (                                   # noqa: F401
    entropy, d_entropy, inv_, is_pos_def, batch_sqrtm,
    eogt, vectorized_eogt_dist, compute_distance_diagonal,
    geometric_mean, vectorized_geometric_mean, trans_interpolate,
    matrix_sqrt, matrix_inv_sqrt, geodesic_covariance_interpolation,
    omt_map, gmm_pdf_scipy, prob_gmm_kdim, sample_gmm_1d, sample_gmm_kdim,
    map_smp, fwd_map, inv_transport,
    points_transport_, points_transport_vectorized, dynamic_points_transport,
    mmd_rbf, compute_mmd, big_transport_cost,
    identify_most_costly_points, bhattacharyya_distance, merge_gmm_components,
)
from .gauss import points_transport as gaussian_points_transport
from .gauss import transport_cost as gaussian_transport_cost

# --- Exponential / Gaussian-like factorised components (CPU) ------------------
from .exp_cpu import (                                 # noqa: F401
    DoubleExponential, GaussianLike, transport_map, asym_exp_pdf,
    fit_gaussian, fit_asym_exp, init_clusters, compute_mixture_bic,
    em_mixture, eval_mixture, plot_mixture, plot_mixture_nd,
    plot_omt_coupling, plot_omt_coupling_nd,
    W2TransportCalculator, W2_exp, W2_gaussian, W2_exp_gauss,
)
from .exp_cpu import exp_fitting as exp_fitting_cpu
from .exp_cpu import vectorized_W2_cost_matrix as vectorized_W2_cost_matrix_cpu
from .exp_cpu import points_transport as mixture_points_transport_cpu


def _gpu():
    from . import exp_gpu
    return exp_gpu


# --- Device-dispatching entry points ------------------------------------------
def exp_fitting(X, K=None, max_K=None, n_iter=500, bw=0.25, tol=1e-8, device=None, verbose=True):
    """Exponential-mixture EM fit.

    CPU: ``exp_cpu.exp_fitting`` (``K=None`` selects K by BIC up to ``max_K``).
    GPU: ``exp_gpu.exp_fitting_gpu`` (needs a fixed ``K``; ``bw`` is not used).
    """
    device = resolve_device(device)
    if is_cuda(device) and K is not None:
        return _gpu().exp_fitting_gpu(X, K=K, n_iter=n_iter, tol=tol, device=device, verbose=verbose)
    return exp_fitting_cpu(X, K=K, max_K=max_K, n_iter=n_iter, bw=bw, tol=tol)


def vectorized_W2_cost_matrix(mean_s, c_rates_s, d_rates_s, types_s,
                              mean_t, c_rates_t, d_rates_t, types_t, device=None):
    """Closed-form W2 cost between all pairs of factorised Exp / Gaussian components."""
    device = resolve_device(device)
    if is_cuda(device):
        return _gpu().vectorized_W2_cost_matrix_gpu(mean_s, c_rates_s, d_rates_s, types_s,
                                                    mean_t, c_rates_t, d_rates_t, types_t,
                                                    device=device)
    return vectorized_W2_cost_matrix_cpu(mean_s, c_rates_s, d_rates_s, types_s,
                                         mean_t, c_rates_t, d_rates_t, types_t)


def mixture_points_transport(x, weights, solver, device=None):
    """OMT map (Eq. 9) for a solution of the general solver (``solver['mm_s']``).

    Each point goes to the nearest source component ``i``, a target component
    ``j ~ w_ij / sum_j w_ij`` is drawn and the 1-D quantile maps ``T_ij`` are
    applied per coordinate.

    On a CUDA device the Exp and mixed cases run on the GPU
    (``points_transport_gpu``; same rule, torch RNG). All-Gaussian solutions use
    the full-covariance Gaussian map, which exists only on the CPU.
    """
    device = resolve_device(device)
    types_s = solver['mm_s']['types']
    types_t = solver['mm_t']['types']
    all_gauss = (all(t in ('Gaussian', 'A') for t in types_s)
                 and all(t in ('Gaussian', 'A') for t in types_t))
    if is_cuda(device) and not all_gauss:
        return _gpu().points_transport_gpu(x, weights, solver, device=device)
    return mixture_points_transport_cpu(x, weights, solver)


def points_transport(x, weights, solver, direction="fwd", device=None, **kwargs):
    """Transport points with an OMT solution from either solver family.

    * General solver (``omtlib.omt``; ``solver['mm_s']``): ``mixture_points_transport``.
      Only the forward map is available.
    * GMM solver (``omtlib.gmm_omt``; ``solver['gmm_s']``):
      ``gauss.points_transport``; ``kwargs`` select the component rule
      (``selection='nearest'`` or ``'posterior'``, ``return_prob``, ...).
    """
    if 'mm_s' in solver:
        if direction != "fwd":
            raise ValueError("The mixture OMT map is only available for direction='fwd'.")
        return mixture_points_transport(x, weights, solver, device=device)
    if 'gmm_s' in solver:
        return gaussian_points_transport(x, weights, solver, direction=direction, **kwargs)
    raise ValueError("solver must come from omtlib.omt (has 'mm_s') or omtlib.gmm_omt (has 'gmm_s').")


def exp_fitting_gpu(*args, **kwargs):
    """GPU exponential-mixture EM (``exp_gpu.exp_fitting_gpu``)."""
    return _gpu().exp_fitting_gpu(*args, **kwargs)


def vectorized_W2_cost_matrix_gpu(*args, **kwargs):
    """GPU W2 cost matrix (``exp_gpu.vectorized_W2_cost_matrix_gpu``)."""
    return _gpu().vectorized_W2_cost_matrix_gpu(*args, **kwargs)


def points_transport_gpu(*args, **kwargs):
    """GPU mixture map (``exp_gpu.points_transport_gpu``)."""
    return _gpu().points_transport_gpu(*args, **kwargs)


def transport_cost(omt_solver, weights):
    """Transport cost sum_ij w_ij W2^2(component_i, component_j) of an OMT solution.

    * GMM solver (``solver['gmm_s']``): Bures-W2 between Gaussian components
      (``gauss.transport_cost``, unchanged).
    * General solver (``solver['mm_s']``): the same sum with the closed-form W2
      cost between factorised components (diagonal case) or the Bures-W2 cost
      (full-covariance Gaussian case). ``gauss.transport_cost`` raised a
      ``KeyError`` for these solutions.
    """
    if 'gmm_s' in omt_solver:
        return gaussian_transport_cost(omt_solver, weights)
    from .solver import mixture_cost_matrix
    mm_s, mm_t = omt_solver['mm_s'], omt_solver['mm_t']
    c_type = 'full' if ('covariances' in mm_s and 'c_rates' not in mm_s
                        and 'covariances' in mm_t and 'c_rates' not in mm_t) else 'diag'
    C = mixture_cost_matrix(mm_s, mm_t, c_type=c_type, eps_gmm=0.0)
    return float(np.sum(np.real(C) * weights))
