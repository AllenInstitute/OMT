"""
omtlib -- unified Optimal Mixture Transport (OMT).

Reference: "A Biconvex Formulation for Stable Transport of Mixture Models with
a Unique Solution" (NeurIPS 2026).

Main API
--------
omt(data_source, data_target, ..., device=None)
    General mixture OMT with exponential ('exp'), Gaussian ('gauss') or mixed
    ('mix') components. Returns ``(omt_w, solver_dict)``. ``device='cuda'``
    fits the exponential mixtures and builds the cost matrix on the GPU.
gmm_omt(data_source, data_target, ...)
    Gaussian-mixture OMT with the closed-form entropic Gaussian cost. Returns
    ``(omt_w, omt_mu, omt_sigma, solver_dict)``.
points_transport(x, omt_w, solver_dict, ..., device=None)
    OMT map T(x) (Eq. 9) for a solution of either solver.
compute_distance_diagonal(mu_s, var_s, mu_t, var_t, eps)
    Entropic Gaussian cost for large diagonal GMMs (ImageNet).

Sub-modules: ``functions`` (component functions, CPU/GPU dispatch), ``solver``,
``utils``, ``vis_tools``, ``presets`` and ``compat.<experiment>`` (drop-in
namespaces reproducing each original experiment copy).
"""
__version__ = "0.1.0"

from .solver import (                                        # noqa: F401
    omt, gmm_omt, mm_ot, mixture_cost_matrix, solve_coupling,
    gmmomt, gmmomt_vectorized, shallow_gmm, gmm_fitting, combine_gmms,
    sample_mm, ot_w2, ot_sinkh, omt_gpu,
)
from .functions import (                                     # noqa: F401
    points_transport, mixture_points_transport, gaussian_points_transport,
    dynamic_points_transport, exp_fitting, vectorized_W2_cost_matrix,
    eogt, vectorized_eogt_dist, compute_distance_diagonal, big_transport_cost,
    sample_gmm_kdim, mmd_rbf, compute_mmd, transport_cost,
    DoubleExponential, GaussianLike, em_mixture,
)
from .utils import resolve_device, gpu_available             # noqa: F401

__all__ = [
    "omt", "gmm_omt", "mm_ot", "mixture_cost_matrix", "solve_coupling",
    "gmmomt", "gmmomt_vectorized", "shallow_gmm", "gmm_fitting", "combine_gmms",
    "sample_mm", "ot_w2", "ot_sinkh", "omt_gpu",
    "points_transport", "mixture_points_transport", "gaussian_points_transport",
    "dynamic_points_transport", "exp_fitting", "vectorized_W2_cost_matrix",
    "eogt", "vectorized_eogt_dist", "compute_distance_diagonal", "big_transport_cost",
    "sample_gmm_kdim", "mmd_rbf", "compute_mmd", "transport_cost",
    "DoubleExponential", "GaussianLike", "em_mixture",
    "resolve_device", "gpu_available",
]
