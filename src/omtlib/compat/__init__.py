"""Drop-in namespaces that reproduce each original OMT copy with the unified code.

``from omtlib.compat.merfish import omt, points_transport`` behaves like
``from solver import omt; from functions import points_transport`` with the
MERFISH copy on ``sys.path``: same signatures, defaults and return values.
"""
