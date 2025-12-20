import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

# Parameters
N = 100   # number of spatial points
L = 0.5   # length of rod
X = np.linspace(0, L, N)
h = L / (N - 1)
k = 0.01  # thermal diffusivity

# PDE discretization
def odefunc(u, t):
    dudt = np.zeros_like(u)
    dudt[0] = 0      # boundary condition at left end
    dudt[-1] = 0     # boundary condition at right end
    for i in range(1, N-1):
        dudt[i] = k * (u[i+1] - 2*u[i] + u[i-1]) / h**2
    return dudt

# Initial condition
init = 100.0 * np.ones(N)
init[0] = 350.0
init[-1] = 620.0

# Time vector
T = np.linspace(0, 10, 200)

# Solve PDE
sol = odeint(odefunc, init, T)

# Plot snapshots
for j in [0, 10, 50, 199]:
    plt.plot(X, sol[j], label=f"t={T[j]:.1f}")
plt.xlabel("Position along rod")
plt.ylabel("Temperature")
plt.legend()
plt.show()