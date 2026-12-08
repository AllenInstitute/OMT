"""
Settings of the original experiment-specific OMT copies.

The unified solvers expose every place where the copies differed as a keyword
argument. These dictionaries record the values each copy used, so that an
experiment can reproduce its original behaviour exactly (the ``omtlib.compat``
modules apply them automatically).

=====================  ==========================================================
Original copy          Used by
=====================  ==========================================================
``omt/src``            Synthetic notebooks, W2 benchmark exponential driver
                       (``omtlib.omt``, ``omtlib.compat.omt_src``)
MERFISH ``omt/``       MERFISH alignment, ImageNet (``omt_src/`` is the same code)
                       (``omtlib.compat.merfish``)
W2benchmark ``omt/``   W2 benchmark Gaussian scripts (gmmot.py, gmm-omt.py, ...)
                       (``omtlib.compat.w2benchmark``)
=====================  ==========================================================
"""

#: GaussianMixture settings of ``W2benchmark/omt/solver.shallow_gmm``
#: (the W2 ``omt`` also forwards its ``max_iter`` to the GMM fit).
W2BENCHMARK_GMM = dict(n_init=5, init_params='k-means++', warm_start=True, tol_per_dim=True)

#: ``gmm_omt`` settings of the MERFISH / ImageNet copy (= the gmm_omt defaults).
MERFISH_OMT = dict(vectorize=True, check_outlier=False, combine=False,
                   eps_w_max=None,          # 0.1 (vectorised), 0.01 (loop)
                   cast_real=True, cvx_solver=None, component_params='list',
                   record_support=False)

#: ``gmm_omt`` settings of the W2-benchmark copy (``gmm_kwargs`` is added at call time).
W2BENCHMARK_OMT = dict(vectorize=False, check_outlier=True, combine=False,
                       eps_w_max=0.01, cast_real=False, cvx_solver='SCS',
                       component_params='zeros', record_support=True)

#: Gaussian map rule of each copy (``gauss.points_transport``).
POINTS_TRANSPORT = {
    'omt_src': dict(selection='nearest'),
    'merfish': dict(selection='posterior', normalize_posterior=False),
    'w2benchmark': dict(selection='posterior', normalize_posterior=True),
}

#: ``omt`` (general solver) settings of ``omt/src`` (= the omt defaults).
OMT_SRC = dict(eps_w_max=0.1, eps_w_min=None, device=None)

#: Omega step of the original GPU solver ``omt_gpu`` (Sinkhorn uses max(eps_w, 0.1)).
OMT_SRC_GPU = dict(eps_w_max=None, eps_w_min=0.1)
