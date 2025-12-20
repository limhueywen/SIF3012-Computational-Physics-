import numpy as np
import matplotlib.pyplot as plt

def solve_poisson(Lx, Ly, dx, dy, rho, epsilon_0, phi_boundary, max_iter=10000, tol=1e-6):
    nx, ny = int(Lx / dx) + 1, int(Ly / dy) + 1
    phi = np.zeros((nx, ny))

    # Apply boundary conditions
    phi[0, :] = phi_boundary["left"]
    phi[-1, :] = phi_boundary["right"]
    phi[:, 0] = phi_boundary["bottom"]
    phi[:, -1] = phi_boundary["top"]

    # Relaxation loop
    for iteration in range(max_iter):
        phi_old = phi.copy()

        # Update potential using the finite difference formula
        for i in range(1, nx - 1):
            for j in range(1, ny - 1):
                phi[i, j] = 0.25 * (
                    phi[i+1, j] + phi[i-1, j] + phi[i, j+1] + phi[i, j-1]
                    - (dx * dy) ** 2 * rho[i, j] / epsilon_0
                )

        # Check for convergence
        error = np.max(np.abs(phi - phi_old))
        if error < tol:
            print(f"Converged after {iteration} iterations with error {error}")
            break
    else:
        print(f"Did not converge after {max_iter} iterations")

    return phi
# Problem parameters
Lx, Ly = 1.0, 1.5  # Domain size in meters
dx, dy = 0.05, 0.05  # Grid spacing in meters
epsilon_0 = 1.0  # Permittivity
# Case (a): rho(x, y) = 0, boundary values as given
rho_a = np.zeros((int(Lx / dx) + 1, int(Ly / dy) + 1))
phi_boundary_a = {
    "left": 1.0,
    "right": 1.0,
    "bottom": 0.0,
    "top": 0.0,
}

phi_a = solve_poisson(Lx, Ly, dx, dy, rho_a, epsilon_0, phi_boundary_a)

# Case (b): rho(x, y)/epsilon_0 = 1 V/m^2, all boundaries at 0 V
rho_b = np.ones((int(Lx / dx) + 1, int(Ly / dy) + 1)) * epsilon_0
phi_boundary_b = {
    "left": 0.0,
    "right": 0.0,
    "bottom": 0.0,
    "top": 0.0,
}

phi_b = solve_poisson(Lx, Ly, dx, dy, rho_b, epsilon_0, phi_boundary_b)

# Plotting the results side by side
x = np.linspace(0, Lx, int(Lx / dx) + 1)
plt.figure(figsize=(12, 6))

# Plot for Case (a)
plt.subplot(1, 2, 1)
plt.plot(x, phi_a[:, int(0.5 * (int(Ly / dy) + 1))], label="y = Ly/2")
plt.title("1D Potential Distribution: Case (a)")
plt.xlabel("x (m)")
plt.ylabel("$\phi(x, y=Ly/2)$ (V)")
plt.grid()
plt.legend()

# Plot for Case (b)
plt.subplot(1, 2, 2)
plt.plot(x, phi_b[:, int(0.5 * (int(Ly / dy) + 1))], label="y = Ly/2")
plt.title("1D Potential Distribution: Case (b)")
plt.xlabel("x (m)")
plt.ylabel("$\phi(x, y=Ly/2)$ (V)")
plt.grid()
plt.legend()

plt.tight_layout()
plt.show()