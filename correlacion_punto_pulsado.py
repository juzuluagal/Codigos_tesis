import numpy as np
import matplotlib.pyplot as plt
from qutip import *
import qutip as qt
import pypulse
import jax.numpy as jnp
from graficadora import grafic
from operadores import N, adag, sm, sp, basis_states,a
from Pulso import generar_pulso_gaussiano
from scipy.interpolate import interp1d
from index_time import tiempo_indexado

wa = 2*np.pi*12.6/100
gc = 2*np.pi*1.5/100
gamma = 2*np.pi * 0.01  
kappa = 2*np.pi * 0.05

#Hamiltoniano Jaynes-Cummings
H_xc=gc*(sm@adag+sp@a)

def static_hamiltonian(w_c):
  H_0= wa*sp@sm+w_c*adag@a
  return H_0
detuning_span=1.5*wa
detunings=np.linspace(-0.025, 0.025, 400)
cavity_omegas=wa+detunings
energies, states=[],[]
#Cálculo autoenergías y autoestados
for w_c in cavity_omegas:
  H=static_hamiltonian(w_c)+H_xc
  eigenvalues, eigenvectors = H.eigenstates()
  energies.append(eigenvalues)
  states.append(eigenvectors)
energies=np.array(energies)
states=np.array(states)
idx_resonance = np.argmin(np.abs(detunings))
resonant_energies_ghz = energies[idx_resonance] / (2 * np.pi)

wc = (2 * np.pi)*12.6/100  # Frecuencia de la cavidad (GHz)
wl = 2 * np.pi * resonant_energies_ghz[2] # Frecuencia del láser (GHz)
f_0, f,frequency_pulse, t_list, temporal_pulse = generar_pulso_gaussiano(wl, gc)


energies, states = H.eigenstates()

# --- Marco Giratorio ---
Delta_cl = wc - wl
Delta_el = wa - wl

H0_rotating_frame = Delta_cl * adag * a + Delta_el * sp * sm + gc * (sp * a + sm * adag)

#Hamiltoniano total en el marco giratorio
H_rotating = [
    H0_rotating_frame,
    [sp, lambda t, args: np.interp(t, t_list, np.array(np.abs(temporal_pulse)))],
    [sm, lambda t, args: np.interp(t, t_list, np.array(np.abs(temporal_pulse)))]
]
# Operadores de colapso
C1_atomic = np.sqrt(gamma) * sm
C2_cavity = np.sqrt(kappa) * a
c_ops = [C1_atomic, C2_cavity]
# Simulación de la evolución temporal
psi0 = qt.tensor(qt.basis(2, 0), qt.basis(N, 0)) # Estado inicial: átomo en estado base, cavidad en vacío
e_ops = [sp*sm, adag*a, states[1] @ states[1].dag(), states[2] @ states[2].dag()]
args = {}
output = qt.mesolve(H_rotating, psi0, t_list, c_ops=c_ops, e_ops=e_ops, args=args)
print('bandera')
#Indexación de tiempo para la interpolación
rho = qt.mesolve(H_rotating, psi0, t_list, c_ops=c_ops, e_ops=[], args=args)
ket_time_series = np.array([ket.full() for ket in rho.states]) 
N_dim = ket_time_series.shape[1] 
shape = (N_dim, N_dim)
dims = a.dims 
interp_functions, real_interp, imag_interp = tiempo_indexado(t_list, N_dim, ket_time_series)

print('bandera 2')
#Operador densidad para cualquier tiempo t
def density_operator(t):
    """
    Calcula el operador densidad interpolado en el tiempo t.
    Devuelve el estado de vacío si t está fuera del rango de t_list.
    """
    t_min = min(t_list)
    t_max = max(t_list)

    if t < t_min or t > t_max:
        interp_matrix = np.zeros(shape, dtype=complex) 
    else:
        interp_matrix = np.zeros(shape, dtype=complex)
        for i in range(shape[0]):
            for j in range(shape[1]):
                real_func, imag_func = interp_functions[(i, j)]
                real_val = real_func(t)
                imag_val = imag_func(t)
                interp_matrix[i, j] = real_val + 1j * imag_val
    
    rho_t = Qobj(interp_matrix, dims=dims, isherm=True).unit() if np.any(interp_matrix) else Qobj(interp_matrix, dims=dims)
    return rho_t
#función de correlación de primer orden
def G_1(t,tau):
    rho_aux=adag*density_operator(t+tau)
    return a*rho_aux  
# Prueba G1(t, 0) vs. <adag a>
t_plot = np.linspace(min(t_list), max(t_list), 100) 
tau_values_ns = [0, 5, 10, 15]

G1_data = []

t_max_sim = max(t_list)

# Bucle para calcular G1(t, tau) para cada valor de tau
for tau in tau_values_ns:
    G1_t_tau = []

    t_plot_valid = t_plot[t_plot + tau <= t_max_sim] 

    for t_val in t_plot_valid:
        # Calcular el operador de correlación G_1(t, tau)
        G1_operator = G_1(t_val, tau)
        # La función de correlación es la traza de este operador
        G1_val = np.trace(G1_operator.full())
        G1_t_tau.append(G1_val)
    
    G1_data.append((t_plot_valid, np.array(G1_t_tau), f'$G^{{(1)}}(t, \\tau={tau})$'))

if G1_data:
    t1, y1, name1 = G1_data[0] 
    y2, name2, c2 = (G1_data[1][1], G1_data[1][2], 'r') if len(G1_data) > 1 else (None, None, None)
    y3, name3, c3 = (G1_data[2][1], G1_data[2][2], 'g') if len(G1_data) > 2 else (None, None, None)
    
import matplotlib.pyplot as plt # Ensure this import is available

# Prepara los datos para la gráfica (asumiendo que G1_data ya está calculado)
if len(G1_data) >= 1:
    
    plt.figure(figsize=(10, 6)) # Create a new figure
    plt.title('Función de Correlación de Primer Orden $G^{(1)}(t, \\tau)$')
    plt.xlabel('Tiempo $t$ (ns)')
    plt.ylabel('Real($G^{(1)}$)')
    plt.grid(True)
    
    # Colores predefinidos para las curvas
    colors = ['b', 'r', 'g', 'm', 'c'] 

    # Bucle para plotear cada conjunto de datos G1(t, tau)
    for i, (t_valid, G1_vals, label) in enumerate(G1_data):
        if i < len(colors):
            # Plotear la parte real de G1
            plt.plot(t_valid, np.real(G1_vals), label=label, color=colors[i])
            
    plt.legend()
    plt.show() # Display the plot


#G1_tau0= np.array([np.trace(G_1(t_val, 0).full()) for t_val in t_plot])
#n_expected = output.expect[1]
#n_interp_func = interp1d(t_list, n_expected, kind='linear')
#n_expected_interp = n_interp_func(t_plot)
#grafic(np.array(t_list), np.array(temporal_pulse),"Intensidad temporal","Pulso dominio tiempo", "tiempo(ns)", "Intensidad")
#grafic(np.array(f), np.array(jnp.abs(frequency_pulse)**2),"Espectro de intensidad","Pulso dominio frecuencia", "Frecuencia (GHz)", "Intensidad",l=True,x_2=f_0)
#grafic(t_list, output.expect[0], 'Población Atómica', 'Evolución de la Población Atómica', 'Tiempo(ns)', 'Población', y2=output.expect[1], name2='Población de Fotones', c2='r')
#grafic(t_list, output.expect[2], r'$|{-}\rangle_1$ Polaritón', 'Evolución de la Población de Polaritones', 'Tiempo(ns)', 'Población', y2=output.expect[3], name2=r'$|{+}\rangle_1$ Polaritón', c2='r')
#grafic(t_plot, np.real(G1_tau0), r'$G^{(1)}(t, 0)$', 'G1(t, 0) vs. Expectation Value', 'Tiempo', 'Valor', y2=n_expected_interp, name2=r'$\langle a^\dagger a \rangle$ (Expected)', c2='r')


