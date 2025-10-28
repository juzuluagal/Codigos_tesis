import numpy as np
import qutip as qt
N = 40
I_a = qt.qeye(2)
I_n = qt.qeye(N)
sm = qt.tensor(qt.destroy(2), I_n)
sp = qt.tensor(qt.create(2), I_n)
a = qt.tensor(I_a, qt.destroy(N))
adag = qt.tensor(I_a, qt.create(N))
basis_states = [
    qt.tensor(qt.basis(2, 0), qt.basis(N, 0)),  # |g, 0>
    qt.tensor(qt.basis(2, 1), qt.basis(N, 0)),  # |e, 0>
    qt.tensor(qt.basis(2, 0), qt.basis(N, 1)),  # |g, 1>
    qt.tensor(qt.basis(2, 1), qt.basis(N, 1)),  # |e, 1>
    qt.tensor(qt.basis(2, 0), qt.basis(N, 2))   # |g, 2>
]
