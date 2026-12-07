"""Shared SPT bounds and the project conversion from N to friction angle."""
import numpy as np

N_MIN = 0.0
N_MAX = 50.0
PHI_MAX_DEG = 40.0


def n_to_phi(n_value):
    return np.minimum(np.sqrt(15.0 * np.clip(n_value, N_MIN, N_MAX)) + 15.0, PHI_MAX_DEG)
