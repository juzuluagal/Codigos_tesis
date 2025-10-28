import numpy as np
from scipy.interpolate import interp1d
def tiempo_indexado(t,D,s):
    interp_functions = {}
    for i in range(D):
        for j in range(D):

            psi_i_time_series = s[:, i, 0] 

            psi_j_conj_time_series = np.conj(s[:, j, 0])

            rho_ij_time_series = psi_i_time_series * psi_j_conj_time_series


            real_interp = interp1d(t, np.real(rho_ij_time_series), kind='linear', fill_value='extrapolate')
            imag_interp = interp1d(t, np.imag(rho_ij_time_series), kind='linear', fill_value='extrapolate')

            interp_functions[(i, j)] = (real_interp, imag_interp)
    return interp_functions, real_interp, imag_interp