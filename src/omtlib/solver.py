"""
Unified OMT solvers (CPU and GPU).

Two solver families are provided, matching the two lineages of the original
experiment code:

* ``omt`` / ``mm_ot`` -- general mixture OMT (exponential, Gaussian or mixed
  components) from ``omt/src/general_solver.py``. Used by the Synthetic
  notebooks and the W2 benchmark exponential driver. ``device="cuda"`` runs the
  exponential-mixture EM fit and the component cost matrix on the GPU.
* ``gmm_omt`` / ``gmmomt`` / ``gmmomt_vectorized`` -- Gaussian-mixture OMT with
  the closed-form entropic Gaussian cost, from the ``solver.py`` copies of the
  MERFISH, ImageNet and W2 benchmark experiments. Returns
  ``(omt_w, omt_mu, omt_sigma, solver_dict)`` like the originals.

Wherever the experiment copies disagreed, the difference is an explicit keyword
argument (``eps_w_max``, ``gmm_n_init``, ``cvx_solver``, ...). The defaults of the
public functions follow ``omt/src`` (general solver) and MERFISH (GMM solver);
:mod:`omtlib.presets` holds the settings of every original copy.
"""
import time
import warnings

import numpy as np
import cvxpy as cvx
import ot
from scipy.linalg import cholesky
from scipy.linalg import sqrtm as scipy_sqrtm
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture

from .gauss import eogt, vectorized_eogt_dist
from .exp_cpu import em_mixture, exp_fitting, vectorized_W2_cost_matrix
from .utils import resolve_device, is_cuda


# =============================================================================
# Shared: discrete OT step on the component cost matrix (Omega step)
# =============================================================================
def _clip_eps_w(eps_w, eps_w_max=None, eps_w_min=None):
    """Sinkhorn regularisation actually used for the Omega step.

    The original copies clip ``eps_w`` differently before calling Sinkhorn:
    ``min(eps_w, 0.1)`` (omt/src, MERFISH vectorized), ``min(eps_w, 0.01)``
    (W2 benchmark, gmmomt) and ``max(eps_w, 0.1)`` (omt/src GPU solver).
    """
    if eps_w_max is not None:
        eps_w = np.min([eps_w, eps_w_max])
    if eps_w_min is not None:
        eps_w = max(eps_w, eps_w_min)
    return eps_w


def _sanitize_cost(C, verbose=False, complex_policy="real"):
    """Make the component cost matrix real and finite.

    Valid (real, finite) cost matrices are returned unchanged, so this never
    alters a well-posed problem. It replaces an interactive ``pdb`` breakpoint
    in the original CPU solvers.
    """
    realnum_issue = False
    if not np.isrealobj(C):
        if complex_policy == "raise":
            raise ValueError("Component cost matrix is not real-valued.")
        if verbose:
            print("C matrix is not real-valued, converting to real.")
        C = np.real(C)
        realnum_issue = True
    if np.any(np.isnan(C)) or np.any(np.isinf(C)):
        C_max = np.nanmax(C[np.isfinite(C)]) if np.any(np.isfinite(C)) else 1e6
        C = np.nan_to_num(C, nan=C_max, posinf=C_max, neginf=0.0)
        warnings.warn(f"Cost matrix had inf/nan entries, clamped to {C_max:.4g}.")
    return C, realnum_issue


def solve_coupling(C, alpha_s, alpha_t, eps_w=0.0, method='cvx', max_iter=10000,
                   stop_thr=1e-6, eps_w_max=0.1, eps_w_min=None, cvx_solver='SCS',
                   cvx_retry=True, verbose=False):
    """Solve for the component coupling Omega given the cost matrix ``C``.

    method:
        ``'cvx'``      min <C, W> + eps_w KL(W | alpha_s alpha_t^T), cvxpy/SCS.
        ``'sinkhorn'`` POT ``ot.bregman.sinkhorn`` with the clipped ``eps_w``.
        ``'w2'``       unregularised OT, POT ``ot.emd``.

    Returns ``(omt_w, total_cost, n_iter)``.
    """
    K_s, K_t = C.shape
    if K_s == 1 and K_t == 1:
        return np.ones((1, 1)), C[0, 0], 0.

    if method == 'cvx':
        A = np.ones(K_t)
        B = np.ones(K_s)
        solver = getattr(cvx, cvx_solver)
        while True:
            x = cvx.Variable((K_s, K_t), nonneg=True)
            constraints = [x @ A == alpha_s]
            constraints += [x.T @ B == alpha_t]
            objective = cvx.Minimize(cvx.sum(cvx.multiply(C, x)) + eps_w * cvx.sum(cvx.kl_div(x, alpha_s[:, None] @ alpha_t[None, :])))
            problem = cvx.Problem(objective, constraints)
            if cvx_solver == 'SCS':
                problem.solve(solver=solver, max_iters=int(max_iter), eps=stop_thr)
            else:
                problem.solve(solver=solver)
            total_cost = problem.value
            omt_w = x.value
            if omt_w is not None or not cvx_retry:
                break
            # Same recovery as the original solvers: increase eps_w and retry.
            eps_w += 0.01
            print("Warning: NaN weights detected.")
        if omt_w is None:
            raise RuntimeError(
                f"CVX solver failed (status: {problem.status}). "
                f"Cost matrix range: [{C.min():.2f}, {C.max():.2f}]. "
                f"Try increasing eps_w or using method='w2'.")
        omt_w = omt_w / np.sum(omt_w)
        n_iter = problem.solver_stats.num_iters

    elif method == 'sinkhorn':
        eps_w = _clip_eps_w(eps_w, eps_w_max, eps_w_min)
        omt_w, solver_log = ot.bregman.sinkhorn(alpha_s, alpha_t, C, eps_w, numItermax=int(max_iter), stopThr=stop_thr, log=True)
        total_cost = np.sum(omt_w * C)
        n_iter = solver_log['niter']

    elif method == 'w2':
        omt_w = ot.emd(alpha_s, alpha_t, C, numItermax=int(max_iter))
        total_cost = np.sum(omt_w * C)
        n_iter = max_iter
    else:
        raise ValueError("Method not recognized. Choose 'cvx', 'sinkhorn', or 'w2'.")

    return omt_w, total_cost, n_iter


def _solver_summary(omt_w, alpha_s, alpha_t, method, total_cost, n_iter, t0, t1, verbose):
    delta_source = np.linalg.norm(np.sum(omt_w, axis=1) - alpha_s)
    delta_target = np.linalg.norm(np.sum(omt_w, axis=0) - alpha_t)
    if verbose:
        print("Total transportation cost:", total_cost)
        print("Discrepence in marginals' weights:", delta_source, delta_target)
        print("Number of iterations:", n_iter)
        print("Time taken for transportation optimzation:", t1 - t0, "seconds")
    return {
        'method': method,
        'total_cost': total_cost,
        'delta_source': delta_source,
        'delta_target': delta_target,
        'omt_time_taken': t1 - t0,
        'n_iter': n_iter,
    }


def _remove_outliers(data_source, data_target, random_state=None):
    Isofor = IsolationForest(max_samples=10000, n_estimators=1000, contamination=0.1, random_state=random_state)
    Isofor.fit(data_source)
    scores = Isofor.predict(data_source)
    data_source = data_source[scores == 1]
    Isofor.fit(data_target)
    scores = Isofor.predict(data_target)
    data_target = data_target[scores == 1]
    return data_source, data_target


# =============================================================================
# General mixture OMT (exponential / Gaussian / mixed components)
# omt/src/general_solver.py (+ GPU path of omt/src/exp_functions_gpu.py)
# =============================================================================
def _safe_sqrtm(A):
    S = scipy_sqrtm(A)
    if np.isrealobj(A):
        S = S.real
    return S


def _sqrtm_2x2(M):
    """Closed-form square root of a 2x2 symmetric PD matrix."""
    t = M[0, 0] + M[1, 1]
    d = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    s = np.sqrt(max(d, 0.0))
    tau = np.sqrt(max(t + 2.0 * s, 0.0))
    if tau < 1e-15:
        return np.zeros_like(M)
    return (M + s * np.eye(2)) / tau


def _bures_W2_cost_matrix(means_s, covs_s, means_t, covs_t):
    K_s = means_s.shape[0]
    K_t = means_t.shape[0]
    D = means_s.shape[1]
    use_2x2 = (D == 2)

    diff_mu_sq = np.sum((means_s[:, np.newaxis, :] - means_t[np.newaxis, :, :]) ** 2, axis=2)
    tr_s = np.trace(covs_s, axis1=1, axis2=2)
    tr_t = np.trace(covs_t, axis1=1, axis2=2)

    C = diff_mu_sq + tr_s[:, np.newaxis] + tr_t[np.newaxis, :]

    if use_2x2:
        sqrt_cache = np.array([_sqrtm_2x2(covs_s[i]) for i in range(K_s)])
        for i in range(K_s):
            sqrt_Si = sqrt_cache[i]
            for j in range(K_t):
                inner = sqrt_Si @ covs_t[j] @ sqrt_Si
                sqrt_inner = _sqrtm_2x2(inner)
                C[i, j] -= 2.0 * np.trace(sqrt_inner)
    else:
        for i in range(K_s):
            sqrt_Si = _safe_sqrtm(covs_s[i])
            for j in range(K_t):
                inner = sqrt_Si @ covs_t[j] @ sqrt_Si
                sqrt_inner = _safe_sqrtm(inner)
                C[i, j] -= 2.0 * np.trace(sqrt_inner)

    np.maximum(C, 0.0, out=C)
    return C


def _fit_one(data, mode, n_components, cov_type, reg_covar, n_iter_em,
             random_seed, verbose, force_diag=False, device=None):
    """Fit a single side (source or target) according to its mode.

    On a CUDA device the exponential EM (``mode='exp'``) runs on the GPU
    (``exp_fitting_gpu``). Gaussian fitting (sklearn) and the mixed EM have no
    GPU version and run on the CPU.
    """
    valid_modes = ('gauss', 'exp', 'mix')
    if mode not in valid_modes:
        raise ValueError(f"fitting_mode '{mode}' not recognized. Choose from {valid_modes}.")

    if mode == 'gauss':
        ct = 'diag' if force_diag else cov_type
        mm = gmm_fitting(data, n_components, covariance_type=ct,
                         reg_covar=reg_covar, random_state=random_seed, verbose=verbose)
    elif mode == 'exp':
        if is_cuda(device):
            from .exp_gpu import exp_fitting_gpu
            mm = exp_fitting_gpu(data, K=n_components, n_iter=n_iter_em, device=device, verbose=verbose)
        else:
            mm = exp_fitting(data, K=n_components, n_iter=n_iter_em, bw=0.15)
    else:
        if is_cuda(device) and verbose:
            print("fitting_mode='mix' has no GPU implementation; fitting on the CPU.")
        mm = em_mixture(data, K=n_components, n_iter=n_iter_em, bw=0.15)
        mm["n_iter"] = n_iter_em
    return mm


def omt(
        data_source,
        data_target,
        n_components=(100, 100),
        eps_gmm=0.1,
        eps_w=0.0,
        method='cvx',
        fitting_mode='mix',
        fitting_mode_source=None,
        fitting_mode_target=None,
        cov_type='full',
        reg_covar=1e-6,
        max_iter=10000,
        n_iter_em=500,
        stop_thr=1e-6,
        random_seed=None,
        verbose=False,
        check_outlier=False,
        reshape_cov=False,
        device=None,
        eps_w_max=0.1,
        eps_w_min=None,
        ):
    """General mixture OMT (omt/src ``general_solver.omt``).

    Fits a mixture to each side (``fitting_mode`` 'exp', 'gauss' or 'mix',
    per side with ``fitting_mode_source`` / ``fitting_mode_target``), builds the
    component cost matrix and solves for the coupling Omega.

    device:
        ``None`` or ``'cpu'`` -- CPU (identical to the original solver).
        ``'cuda'``, ``'cuda:0'``, ``'auto'`` or a ``torch.device`` -- exponential
        EM fit and W2 cost matrix on the GPU; the small Omega problem is always
        solved on the CPU (cvxpy / POT).

    Returns:
        ``(omt_w, solver_dict)``; ``solver_dict['mm_s']`` / ``['mm_t']`` hold
        the fitted mixtures, used by ``points_transport``.
    """
    device = resolve_device(device)
    fm_s = fitting_mode_source if fitting_mode_source is not None else fitting_mode
    fm_t = fitting_mode_target if fitting_mode_target is not None else fitting_mode

    if n_components[0] > data_source.shape[0] or n_components[1] > data_target.shape[0]:
        raise ValueError("Number of components cannot exceed number of samples!")
    if eps_gmm < 0:
        raise ValueError("eps_gmm must be non-negative!")
    if eps_w < 0:
        raise ValueError("eps_w must be non-negative!")
    if method not in ['cvx', 'sinkhorn', 'w2']:
        raise ValueError("Method not recognized. Choose 'cvx', 'sinkhorn', or 'w2'.")

    t0 = time.time()

    if check_outlier:
        data_source, data_target = _remove_outliers(data_source, data_target, random_seed)

    both_gauss = (fm_s == 'gauss' and fm_t == 'gauss')
    mm_s = _fit_one(data_source, fm_s, n_components[0], cov_type, reg_covar, n_iter_em,
                    random_seed, verbose, force_diag=(fm_s == 'gauss' and not both_gauss), device=device)
    mm_t = _fit_one(data_target, fm_t, n_components[1], cov_type, reg_covar, n_iter_em,
                    random_seed, verbose, force_diag=(fm_t == 'gauss' and not both_gauss), device=device)

    t1 = time.time()
    if verbose:
        print("Number of components in source:", n_components[0])
        print("Number of components in target:", n_components[1])
        print("Fitting mode: source=%s, target=%s" % (fm_s, fm_t))
        print("Time taken for fitting:", t1 - t0, "seconds")

    c_type = 'full' if (both_gauss and cov_type == 'full') else 'diag'
    omt_w, solver_dict = mm_ot(
                                mm_s=mm_s,
                                mm_t=mm_t,
                                c_type=c_type,
                                eps_gmm=eps_gmm,
                                eps_w=eps_w,
                                method=method,
                                max_iter=max_iter,
                                stop_thr=stop_thr,
                                verbose=verbose,
                                device=device,
                                eps_w_max=eps_w_max,
                                eps_w_min=eps_w_min,
                                )

    solver_dict['mm_s'] = mm_s
    solver_dict['mm_t'] = mm_t
    solver_dict['fitting_mode_source'] = fm_s
    solver_dict['fitting_mode_target'] = fm_t
    solver_dict['device'] = str(device)
    solver_dict['mm_time_taken'] = t1 - t0
    solver_dict['n_total_iter'] = mm_s["n_iter"] + mm_t["n_iter"] + solver_dict['n_iter']
    solver_dict['time'] = solver_dict['omt_time_taken'] + solver_dict['mm_time_taken']

    if verbose:
        print("Number of total iterations:", solver_dict['n_total_iter'])
        print("Total time taken:", solver_dict['time'], "seconds")

    return omt_w, solver_dict


def mixture_cost_matrix(mm_s, mm_t, c_type='full', eps_gmm=0.1, device=None):
    """Component cost matrix between two fitted mixtures.

    ``c_type='full'``: entropic Gaussian cost (``vectorized_eogt_dist``) with
    full covariances. Otherwise: closed-form W2 cost between factorised
    exponential / Gaussian components (``vectorized_W2_cost_matrix``), on the
    GPU when ``device`` is a CUDA device.
    """
    K_s = mm_s["K"]
    K_t = mm_t["K"]
    if not isinstance(eps_gmm, (list, tuple, np.ndarray)):
        eps_gmm = np.full(K_s * K_t, eps_gmm)
    else:
        eps_gmm = np.asarray(eps_gmm).flatten()

    if c_type == 'full':
        mean_s = np.atleast_2d(mm_s["means"])
        mean_t = np.atleast_2d(mm_t["means"])
        sigma_s = np.atleast_3d(mm_s["covariances"])
        sigma_t = np.atleast_3d(mm_t["covariances"])

        mean_s_vec = mean_s[:, np.newaxis, :]
        mean_t_vec = mean_t[np.newaxis, :, :]
        sigma_s_vec = sigma_s[:, np.newaxis, ...]
        sigma_t_vec = sigma_t[np.newaxis, :, ...]
        eps_gmm_mat = eps_gmm.reshape(K_s, K_t)
        return vectorized_eogt_dist(mean_s_vec, mean_t_vec, sigma_s_vec, sigma_t_vec, eps_gmm_mat)

    args = (np.atleast_2d(mm_s["means"]), np.atleast_2d(mm_s["c_rates"]),
            np.atleast_2d(mm_s["d_rates"]), mm_s["types"],
            np.atleast_2d(mm_t["means"]), np.atleast_2d(mm_t["c_rates"]),
            np.atleast_2d(mm_t["d_rates"]), mm_t["types"])
    if is_cuda(device):
        from .exp_gpu import vectorized_W2_cost_matrix_gpu
        return vectorized_W2_cost_matrix_gpu(*args, device=device)
    return vectorized_W2_cost_matrix(*args)


def mm_ot(mm_s,
          mm_t,
          c_type='full',
          eps_gmm=0.1,
          eps_w=0.0,
          method='cvx',
          max_iter=10000,
          stop_thr=1e-6,
          verbose=False,
          n_jobs=8,
          device=None,
          eps_w_max=0.1,
          eps_w_min=None,
          ):
    """Omega step of the general solver for two fitted mixtures.

    Returns ``(omt_w, solver_dict)``.
    """
    alpha_s = mm_s["weights"]
    alpha_t = mm_t["weights"]

    t0 = time.time()
    C = mixture_cost_matrix(mm_s, mm_t, c_type=c_type, eps_gmm=eps_gmm,
                            device=resolve_device(device))
    C, _ = _sanitize_cost(C, verbose=verbose)

    omt_w, total_cost, n_iter = solve_coupling(
        C, alpha_s, alpha_t, eps_w=eps_w, method=method, max_iter=max_iter,
        stop_thr=stop_thr, eps_w_max=eps_w_max, eps_w_min=eps_w_min, verbose=verbose)
    t1 = time.time()

    solver_dict = _solver_summary(omt_w, alpha_s, alpha_t, method, total_cost, n_iter, t0, t1, verbose)
    solver_dict['cost_matrix'] = C
    return omt_w, solver_dict


def gmm_fitting(x, n_components, covariance_type='full', reg_covar=1e-6, random_state=None, verbose=False):
    """Gaussian mixture fit returned in the dict format of the general solver."""
    if random_state is not None and not isinstance(random_state, (int, np.integer)):
        raise ValueError("random_state must be an integer or None.")

    # check if x is a 2D array
    if x.ndim != 2:
        x = np.array(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        else:
            raise ValueError("Input data must be a 2D array.")

    # --- Fit GMM ---
    gmm = GaussianMixture(
                        n_components=n_components,
                        covariance_type=covariance_type,
                        random_state=random_state,
                        reg_covar=reg_covar,
                        )
    gmm.fit(x)

    if verbose:
        print(f"Fitted a GMM with {n_components} components.")
        print(f"Model converged: {gmm.converged_}")
        print(f"Number of iterations: {gmm.n_iter_}")
        print("-" * 50)

    covariances = gmm.covariances_
    result = dict(K=n_components,
                  types=['Gaussian'] * n_components,
                  weights=gmm.weights_,
                  means=gmm.means_,
                  covariances=covariances,
                  n_iter=gmm.n_iter_)

    if covariance_type == 'diag':
        covariances = np.array([np.diag(c) for c in covariances])
        result['covariances'] = covariances
        sigmas = np.sqrt(gmm.covariances_)
        result['c_rates'] = 1.0 / (sigmas * np.sqrt(2.0))
        result['d_rates'] = 1.0 / (sigmas * np.sqrt(2.0))

    return result


def sample_mm(mm_params, n_samples, random_state=None):
    """Draw samples from a fitted mixture (general-solver dict format)."""
    rng = np.random.default_rng(random_state)
    weights = mm_params['weights']
    means = mm_params['means']
    K = mm_params['K']
    D = means.shape[1] if means.ndim > 1 else 1

    labels = rng.choice(K, size=n_samples, p=weights)
    samples = np.zeros((n_samples, D))

    if 'covariances' in mm_params:
        covs = mm_params['covariances']
        for k in range(K):
            mask = labels == k
            nk = mask.sum()
            if nk == 0:
                continue
            samples[mask] = rng.multivariate_normal(means[k], covs[k], size=nk)
    else:
        from .exp_cpu import DoubleExponential, GaussianLike
        types = mm_params['types']
        c_rates = mm_params['c_rates']
        d_rates = mm_params['d_rates']
        for k in range(K):
            mask = labels == k
            nk = mask.sum()
            if nk == 0:
                continue
            for d in range(D):
                if types[k] in ('Gaussian', 'G'):
                    dist = GaussianLike(means[k, d], c_rates[k, d], d_rates[k, d])
                else:
                    dist = DoubleExponential(means[k, d], c_rates[k, d], d_rates[k, d])
                u = rng.random(nk)
                samples[mask, d] = dist.inv_cdf(u)

    return samples, labels


def points_transport_mm(data_source, omt_w, solver_dict, device=None):
    """OMT map (Eq. 9) for a general-solver solution."""
    from .functions import mixture_points_transport
    return mixture_points_transport(data_source, omt_w, solver_dict, device=device)


# =============================================================================
# Gaussian-mixture OMT with closed-form entropic Gaussian cost
# MERFISH / ImageNet omt_src, W2benchmark/omt, W2benchmark/omtnew solver.py
# =============================================================================
def combine_gmms(gmm_list):
    """
    Combine multiple GMMs (fitted on disjoint subsets of features)
    into one high-dimensional GMM by Cartesian product of components.

    Parameters
    ----------
    gmm_list : list of GaussianMixture
        Each GaussianMixture must be fitted on disjoint subsets of features.

    Returns
    -------
    combined : GaussianMixture
        New GaussianMixture object with combined weights, means, covariances.
    """
    import itertools
    n_components = [len(m.weights_) for m in gmm_list]
    dim_parts = [m.means_.shape[1] for m in gmm_list]
    total_dim = sum(dim_parts)

    # Generate all combinations of component indices
    index_combinations = list(itertools.product(*[range(n) for n in n_components]))

    combined_weights = []
    combined_means = []
    combined_covariances = []

    for combo in index_combinations:
        # --- Combined weight ---
        w = 1.0
        for mi, ci in enumerate(combo):
            w *= gmm_list[mi].weights_[ci]
        combined_weights.append(w)

        # --- Combined mean ---
        mean_parts = [gmm_list[mi].means_[ci] for mi, ci in enumerate(combo)]
        mean_full = np.concatenate(mean_parts)
        combined_means.append(mean_full)

        # --- Combined covariance (block diagonal) ---
        cov_blocks = [gmm_list[mi].covariances_[ci] for mi, ci in enumerate(combo)]
        cov_full = np.zeros((total_dim, total_dim))
        start = 0
        for part_dim, cov in zip(dim_parts, cov_blocks):
            cov_full[start:start+part_dim, start:start+part_dim] = cov
            start += part_dim
        combined_covariances.append(cov_full)

    combined_iterations = [gmm_list[mi].n_iter_ for mi, ci in enumerate(combo)]
    combined_convergence = all(gmm_list[mi].converged_ for mi, ci in enumerate(combo))

    combined_weights = np.array(combined_weights)
    combined_means = np.array(combined_means)
    combined_covariances = np.array(combined_covariances)

    # --- Create new GaussianMixture object ---
    combined_gmm = GaussianMixture(
        n_components=len(combined_weights),
        covariance_type="full"
    )
    combined_gmm.weights_ = combined_weights
    combined_gmm.means_ = combined_means
    combined_gmm.covariances_ = combined_covariances
    combined_gmm.n_iter_ = np.sum(combined_iterations)
    combined_gmm.converged_ = combined_convergence

    # Compute precisions as sklearn expects
    try:
        precisions = np.linalg.inv(combined_covariances)
    except Exception:
        precisions = np.linalg.pinv(combined_covariances + 1e-6 * np.eye(total_dim))

    precisions_cholesky = np.array([
        cholesky(prec, lower=False) for prec in precisions
    ])

    combined_gmm.precisions_ = precisions
    combined_gmm.precisions_cholesky_ = precisions_cholesky

    return combined_gmm


def shallow_gmm(x, n_components, covariance_type='full', reg_covar=1e-6, random_state=None,
                verbose=False, max_iter=100, n_init=1, init_params='kmeans', warm_start=False,
                tol=1e-3, tol_per_dim=False, combine=False):
    """Fit a sklearn ``GaussianMixture``.

    The defaults reproduce the MERFISH / ImageNet copy (sklearn defaults with
    ``random_state`` and ``reg_covar``). The W2-benchmark copy corresponds to
    ``max_iter=<solver max_iter>, n_init=5, init_params='k-means++',
    warm_start=True, tol_per_dim=True`` (``tol / d``), see
    :data:`omtlib.presets.W2BENCHMARK_GMM`. ``combine=True`` (W2 benchmark,
    d > 16) fits independent GMMs on blocks of 16 features and combines them
    by Cartesian product (:func:`combine_gmms`).
    """
    if random_state is not None and not isinstance(random_state, (int, np.integer)):
        raise ValueError("random_state must be an integer or None.")

    # check if x is a 2D array
    if x.ndim != 2:
        x = np.array(x)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        else:
            raise ValueError("Input data must be a 2D array.")

    dim = x.shape[1]
    gmm_tol = tol / dim if tol_per_dim else tol

    def _new(n):
        return GaussianMixture(
                        n_components=n,
                        covariance_type=covariance_type,
                        n_init=n_init,
                        max_iter=max_iter,
                        warm_start=warm_start,
                        tol=gmm_tol,
                        init_params=init_params,
                        random_state=random_state,
                        reg_covar=reg_covar,
                        )

    if combine and dim > 16:
        gmm_ = []
        num_gmm = dim // 16 + (int(dim % 16 != 0))
        n_components_ = n_components // num_gmm + (int(n_components % num_gmm != 0))
        if verbose:
            print(f"Splitting GMM into {num_gmm} components with {n_components_} each for {dim} dimensions.")
        for n_gmm in range(num_gmm):
            gmm__ = _new(n_components_)
            gmm__.fit(x[:, n_gmm*16:min((n_gmm+1)*16, dim)])
            gmm_.append(gmm__)
        if verbose:
            print(f"Learning splitted GMM for {dim} dimensions.")
        gmm = combine_gmms(gmm_)
    else:
        gmm = _new(n_components)
        gmm.fit(x)

    if verbose:
        print(f"Fitted a GMM with {len(gmm.weights_)} components.")
        print(f"Model converged: {gmm.converged_}")
        print(f"Number of iterations: {gmm.n_iter_}")
        print("-" * 50)

    return gmm


def gmmomt(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1, eps_w=0.0,
           method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False,
           eps_w_max=0.01, cvx_solver='SCS', component_params='list'):
    """Gaussian OMT with a loop over component pairs (``eogt`` per pair).

    ``component_params='list'`` returns the per-pair entropic plan parameters
    as object arrays (MERFISH copy); ``'zeros'`` returns zero arrays of shape
    (K_s, K_t, d) / (K_s, K_t, d, d) (W2-benchmark copy).
    ``cvx_solver``: 'SCS' (W2 benchmark, omtnew) or 'HiGHS' (MERFISH copy;
    HiGHS cannot solve the KL term, i.e. only works with ``eps_w = 0``).
    """
    if isinstance(alpha_s, (list, tuple, np.ndarray)):
        K_s = len(alpha_s)
    else:
        K_s = 1

    if isinstance(alpha_t, (list, tuple, np.ndarray)):
        K_t = len(alpha_t)
    else:
        K_t = 1

    if not isinstance(eps_gmm, (list, tuple, np.ndarray)):
        eps_gmm = np.ones(K_s*K_t) * eps_gmm

    d = np.atleast_2d(mean_s).shape[1]
    C = np.zeros((K_s, K_t))
    if component_params == 'list':
        omt_mu = np.empty((K_s, K_t), dtype=object)
        omt_sigma = np.empty((K_s, K_t), dtype=object)
    else:
        omt_mu = np.zeros((K_s, K_t, d))
        omt_sigma = np.zeros((K_s, K_t, d, d))

    t0 = time.time()

    for i in range(K_s):
        for j in range(K_t):
            dist, pi_mu, pi_sigma = eogt(mean_s[i], mean_t[j], sigma_s[i], sigma_t[j], eps_gmm[i*K_t + j])
            C[i, j] = dist
            if component_params == 'list':
                omt_mu[i, j] = [pi_mu]
                omt_sigma[i, j] = [pi_sigma]

    omt_w, total_cost, n_iter = solve_coupling(
        C, alpha_s, alpha_t, eps_w=eps_w, method=method, max_iter=max_iter, stop_thr=stop_thr,
        eps_w_max=eps_w_max, cvx_solver=cvx_solver, cvx_retry=(cvx_solver == 'SCS'), verbose=verbose)
    t1 = time.time()

    solver_dict = _solver_summary(omt_w, alpha_s, alpha_t, method, total_cost, n_iter, t0, t1, verbose)
    return omt_w, omt_mu, omt_sigma, solver_dict


def gmmomt_vectorized(mean_s, mean_t, sigma_s, sigma_t, alpha_s=1., alpha_t=1., eps_gmm=0.1,
                      eps_w=0.0, method='cvx', max_iter=10000, stop_thr=1e-6, verbose=False,
                      n_jobs=8, eps_w_max=0.1, cast_real=True):
    """Gaussian OMT with the vectorised entropic Gaussian cost matrix.

    ``eps_w_max``: Sinkhorn clip, 0.1 (MERFISH / ImageNet) or 0.01 (W2
    benchmark). ``cast_real``: see :func:`omtlib.gauss.vectorized_eogt_dist`
    (``False`` for the W2-benchmark copy).
    """
    mean_s = np.atleast_2d(mean_s)
    mean_t = np.atleast_2d(mean_t)
    sigma_s = np.atleast_3d(sigma_s)
    sigma_t = np.atleast_3d(sigma_t)

    K_s, d = mean_s.shape
    K_t = mean_t.shape[0]

    if not isinstance(eps_gmm, (list, tuple, np.ndarray)):
        eps_gmm = np.full(K_s * K_t, eps_gmm)
    else:
        eps_gmm = np.asarray(eps_gmm).flatten()

    t0 = time.time()
    mean_s_vec = mean_s[:, np.newaxis, :]       # Shape: (K_s, 1, d)
    mean_t_vec = mean_t[np.newaxis, :, :]       # Shape: (1, K_t, d)

    sigma_s_vec = sigma_s[:, np.newaxis, ...]   # Shape: (K_s, 1, d, d)
    sigma_t_vec = sigma_t[np.newaxis, :, ...]   # Shape: (1, K_t, d, d)

    eps_gmm_mat = eps_gmm.reshape(K_s, K_t)     # Shape: (K_s, K_t)

    t_start = time.time()
    C, omt_mu, omt_sigma = vectorized_eogt_dist(mean_s_vec, mean_t_vec, sigma_s_vec, sigma_t_vec,
                                                eps_gmm_mat, cast_real=cast_real, return_plan=True)
    if verbose:
        print(f"Total time for vectorized calculation: {time.time() - t_start:.2f} seconds")

    C, realnum_issue = _sanitize_cost(C, verbose=verbose)

    omt_w, total_cost, n_iter = solve_coupling(
        C, alpha_s, alpha_t, eps_w=eps_w, method=method, max_iter=max_iter, stop_thr=stop_thr,
        eps_w_max=eps_w_max, verbose=verbose)
    t1 = time.time()

    solver_dict = _solver_summary(omt_w, alpha_s, alpha_t, method, total_cost, n_iter, t0, t1, verbose)
    solver_dict['realnum_issue'] = realnum_issue
    return omt_w, omt_mu, omt_sigma, solver_dict


def gmm_omt(
        data_source,
        data_target,
        n_components=(100, 100),
        eps_gmm=0.1,
        eps_w=0.0,
        method='cvx',
        cov_type='full',
        reg_covar=1e-6,
        max_iter=10000,
        stop_thr=1e-6,
        random_seed=None,
        verbose=False,
        vectorize=True,
        check_outlier=False,
        reshape_cov=False,
        combine=False,
        gmm_kwargs=None,
        eps_w_max=None,
        cast_real=True,
        cvx_solver=None,
        component_params='list',
        record_support=False,
        ):
    """Gaussian-mixture OMT (``solver.omt`` of MERFISH / ImageNet / W2 benchmark).

    Fits a sklearn GMM to each side, computes the entropic Gaussian cost between
    every pair of components and solves for the coupling Omega.

    Defaults reproduce the MERFISH / ImageNet copy. Experiment-specific settings:

    * ``gmm_kwargs``: extra :func:`shallow_gmm` arguments (W2 benchmark:
      ``presets.W2BENCHMARK_GMM``; the W2 copy also passes ``max_iter``).
    * ``eps_w_max``: Sinkhorn clip (None: 0.1 vectorised, 0.01 loop version).
    * ``cvx_solver``: cvxpy solver of the loop version (None: 'HiGHS' as in the
      MERFISH copy when ``component_params='list'``, else 'SCS').
    * ``reshape_cov``: zero the covariance between features (0, 1) and the rest
      (MERFISH: spatial vs gene coordinates).
    * ``record_support``: store the data range in ``solver_dict`` (W2 copy).

    Returns:
        ``(omt_w, omt_mu, omt_sigma, solver_dict)``; ``solver_dict['gmm_s']`` /
        ``['gmm_t']`` hold the fitted GMMs, used by ``points_transport``.
    """
    Ks, Kt = n_components
    if Ks > data_source.shape[0] or Kt > data_target.shape[0]:
        raise ValueError("Number of components cannot exceed number of samples!")
    if eps_gmm < 0:
        raise ValueError("eps_gmm must be non-negative!")
    if eps_w < 0:
        raise ValueError("eps_w must be non-negative!")
    if method not in ['cvx', 'sinkhorn', 'w2']:
        raise ValueError("Method not recognized. Choose 'cvx', 'sinkhorn', or 'w2'.")

    t0 = time.time()

    if check_outlier:
        data_source, data_target = _remove_outliers(data_source, data_target)

    gmm_kwargs = dict(gmm_kwargs or {})
    gmm_s = shallow_gmm(data_source, n_components[0], covariance_type=cov_type, reg_covar=reg_covar,
                        random_state=random_seed, verbose=verbose, combine=combine, **gmm_kwargs)
    gmm_t = shallow_gmm(data_target, n_components[1], covariance_type=cov_type, reg_covar=reg_covar,
                        random_state=random_seed, verbose=verbose, combine=combine, **gmm_kwargs)
    t1 = time.time()
    mean_s = gmm_s.means_
    mean_t = gmm_t.means_
    if cov_type == 'diag':
        gmm_s.covariances_ = np.array([np.diag(gmm_s.covariances_[i]) for i in range(len(gmm_s.covariances_))])
        gmm_t.covariances_ = np.array([np.diag(gmm_t.covariances_[i]) for i in range(len(gmm_t.covariances_))])

    if reshape_cov:
        for gmm in (gmm_s, gmm_t):
            for i in range(len(gmm.covariances_)):
                gmm.covariances_[i][0, 2:] = 0
                gmm.covariances_[i][2:, 0] = 0
                gmm.covariances_[i][1, 2:] = 0
                gmm.covariances_[i][2:, 1] = 0

    sigma_s = gmm_s.covariances_
    sigma_t = gmm_t.covariances_

    alpha_s = gmm_s.weights_
    alpha_t = gmm_t.weights_
    if verbose:
        print("Number of components in source GMM:", len(alpha_s))
        print("Number of components in target GMM:", len(alpha_t))
        print("Time taken for GMM fitting:", t1 - t0, "seconds")

    common = dict(mean_s=mean_s, mean_t=mean_t, sigma_s=sigma_s, sigma_t=sigma_t,
                  alpha_s=alpha_s, alpha_t=alpha_t, eps_gmm=eps_gmm, eps_w=eps_w,
                  method=method, max_iter=max_iter, stop_thr=stop_thr, verbose=verbose)
    if vectorize:
        omt_w, omt_mu, omt_sigma, solver_dict = gmmomt_vectorized(
            **common, eps_w_max=0.1 if eps_w_max is None else eps_w_max, cast_real=cast_real)
    else:
        if cvx_solver is None:
            cvx_solver = 'HiGHS' if component_params == 'list' else 'SCS'
        omt_w, omt_mu, omt_sigma, solver_dict = gmmomt(
            **common, eps_w_max=0.01 if eps_w_max is None else eps_w_max,
            cvx_solver=cvx_solver, component_params=component_params)

    solver_dict['gmm_s'] = gmm_s
    solver_dict['gmm_t'] = gmm_t
    if record_support:
        solver_dict['source_suprng'] = (np.min(data_source, axis=0), np.max(data_source, axis=0))
        solver_dict['target_suprng'] = (np.min(data_target, axis=0), np.max(data_target, axis=0))
    solver_dict['gmm_time_taken'] = t1 - t0
    solver_dict['n_total_iter'] = gmm_s.n_iter_ + gmm_t.n_iter_ + solver_dict['n_iter']
    solver_dict['time'] = solver_dict['omt_time_taken'] + solver_dict['gmm_time_taken']

    if verbose:
        print("Number of total iterations:", solver_dict['n_total_iter'])
        print("Total time taken:", solver_dict['time'], "seconds")

    return omt_w, omt_mu, omt_sigma, solver_dict


# =============================================================================
# Sample-level OT baselines
# =============================================================================
def ot_w2(x_source, x_target, data_source, data_target, max_iter=10000, verbose=False,
          flatten=True, return_cost=True):
    """Exact OT between two weighted point clouds (POT ``ot.emd``), cost normalised by its max.

    ``flatten=True`` treats the inputs as 1-D (``reshape(-1, 1)``; omt/src,
    MERFISH); ``flatten=False`` uses them as (n, d) point clouds (W2 benchmark).
    ``return_cost=False`` returns ``(pi, log)`` as the W2 benchmark / omtnew copies.
    """
    time0 = time.time()
    if flatten:
        M = ot.dist(x_source.reshape((-1, 1)), x_target.reshape((-1, 1)))
    else:
        M = ot.dist(x_source, x_target)
    M /= M.max()
    # Solve the OT problem - Kantorovich formulation
    pi_w2, log_w2 = ot.emd(data_source, data_target, M, numItermax=max_iter, log=True)
    time1 = time.time()
    cost = np.sum(pi_w2 * M)

    if verbose:
        print("Total transportation cost:", cost)
        print("Discrepence in marginals' weights:", sum((np.sum(pi_w2, axis=1) - data_source)**2), sum((np.sum(pi_w2, axis=0) - data_target)**2))
        print("Time taken for transportation optimzation:", time1 - time0, "seconds")

    log_w2['time'] = time1 - time0

    return (pi_w2, log_w2, cost) if return_cost else (pi_w2, log_w2)


def ot_sinkh(x_source, x_target, data_source, data_target, eps=0.1, max_iter=10000, stop_thr=1e-6, verbose=False):
    """Entropic OT between two weighted 1-D point sets (POT Sinkhorn), cost normalised by its max."""
    time0 = time.time()
    M = ot.dist(x_source.reshape((-1, 1)), x_target.reshape((-1, 1)))
    M /= M.max()
    # Solve the OT problem - Kantorovich formulation
    pi_sinkh, log_sinkh = ot.bregman.sinkhorn(data_source, data_target, M, reg=eps, log=True, stopThr=stop_thr)
    time1 = time.time()

    if verbose:
        print("Total transportation cost:", np.sum(pi_sinkh * M))
        print("Discrepence in marginals' weights:", sum((np.sum(pi_sinkh, axis=1) - data_source)**2), sum((np.sum(pi_sinkh, axis=0) - data_target)**2))
        print("Number of iterations:", log_sinkh['niter'])
        print("Time taken for transportation optimzation:", time1 - time0, "seconds")

    log_sinkh['time'] = time1 - time0

    return pi_sinkh, log_sinkh


def omt_gpu(*args, **kwargs):
    """The original GPU solver of omt/src (``exp_functions_gpu.omt_gpu``), unchanged.

    Prefer ``omt(..., device='cuda')``: it uses the same GPU fitting and cost
    matrix but the same Omega step as the CPU solver. ``omt_gpu`` keeps its own
    Omega step, whose Sinkhorn uses ``max(eps_w, 0.1)`` instead of
    ``min(eps_w, 0.1)``.
    """
    from .exp_gpu import omt_gpu as _omt_gpu
    return _omt_gpu(*args, **kwargs)
