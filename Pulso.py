import pypulse
import jax.numpy as jnp
import numpy as np
import numpy as np
import jax.numpy as jnp
import pypulse
def generar_pulso_gaussiano(w, g):
    f_0 = w / (2 * np.pi)
    pulse_fwhm = g / 20
    pulse_area = np.sqrt(2) * jnp.pi / 2
    pulse_type = pypulse.pulses.gaussian

    # --- 1. Pulso en Dominio de Frecuencia ---
    f_lim = pypulse.set_frequency_limits(f_0, pulse_fwhm, pulse_type, pulse_fwhm / 10)
    f = jnp.linspace(-f_lim, f_lim, 50_000) + f_0
    frequency_pulse = pypulse.frequency_field(f, f_0, pulse_fwhm, pulse_area, pulse_type)
    # --- 2. Pulso en Dominio del Tiempo ---
    t_lim = pypulse.set_time_limits(f, frequency_pulse, 0.1 / pulse_fwhm)
    t_list = jnp.linspace(-t_lim, t_lim, 5_000)
    temporal_pulse = pypulse.time_field(f, frequency_pulse, t_list)
    def to_numpy(arr):
    # Función de utilidad para manejar la conversión segura de JAX a NumPy
        if isinstance(arr, (jnp.ndarray, np.ndarray)):
        # block_until_ready fuerza a JAX a terminar la computación
            return np.asarray(arr).copy()
        else:
            return np.asarray(arr)
    return f_0, to_numpy(f), frequency_pulse, t_list, temporal_pulse

    