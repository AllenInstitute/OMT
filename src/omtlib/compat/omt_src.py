"""``omt/src`` copy: general_solver.py, exp_functions.py, exp_functions_gpu.py.

(The data generators of omt/src/utils.py are in experiments/Synthetic/synthetic_data.py.)

The public ``omtlib`` API already follows omt/src; this namespace only gathers
the original module contents under one import, e.g. for the Synthetic notebooks
and the W2 benchmark exponential driver.
"""
from ..gauss import (sample_gmm_kdim, compute_mmd,  # noqa: F401
                     mmd_rbf, dynamic_points_transport, eogt, vectorized_eogt_dist)
from ..exp_cpu import *                                      # noqa: F401,F403
from ..functions import points_transport, transport_cost     # noqa: F401  (dispatch on gmm_s / mm_s)
from ..solver import (omt, mm_ot, gmm_fitting, sample_mm,   # noqa: F401
                      ot_w2, ot_sinkh, points_transport_mm, omt_gpu)
