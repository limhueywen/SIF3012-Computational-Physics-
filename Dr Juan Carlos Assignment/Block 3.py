# Program Name: Block 3.py
# Subject: SIF3012 Computational Physics
# Author: Lim Huey Wen
# Matric Number: 23005873
# email: 23005873@siswa.um.edu.my
# Date of Creation: Tuesday October 28th
# Date of Modification: Wednesday November 20th

# Description Exercise 1: 
# Ordinary Differential Equation (ODE)
# y'' + xy' - xy = 2x
# Boundary Conditions: y(0) = 1, y(2) = 8
# Use Finite Difference Method to solve for y(x) with step h = 0.5
# Code should show an output the matrix that represents the systems of equations

# Exercise 1 Variable Description:
# h (float)                 : Step size for discretization (0.5)
# x_start (float)           : Starting point of domain (0)
# x_end (float)             : Ending point of domain (2)
# N (int)                   : Total number of grid points including boundaries
# x_values (numpy array)    : Array of x coordinates from 0 to 2
# y_values (numpy array)    : Solution values y(x) at each grid point
# A (numpy 2D array)        : Coefficient matrix for the system of linear equations
# b (numpy array)           : Right-hand side vector of the system
# x_i (float)               : Current x coordinate at interior point i
# x_values_ex1 (numpy array): Stored x coordinates for Exercise 1
# y_values_ex1 (numpy array): Stored solution values for Exercise 1

import numpy as np
import matplotlib.pyplot as plt

# Gauss Elimination Function
def gauss_elimination(A, b):
    n = len(b)
    A = A.copy()
    b = b.copy()
    
    # Forward elimination with partial pivoting
    for i in range(n):
        # Pivoting
        max_row = i + np.argmax(np.abs(A[i:, i]))
        if max_row != i:
            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]
        
        # Elimination
        for j in range(i + 1, n):
            factor = A[j][i] / A[i][i]
            A[j] = A[j] - factor * A[i]
            b[j] = b[j] - factor * b[i]
    
    # Backward substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i][i]
    
    return x

# Finite Difference Method for Exercise 1
def finite_difference_ex1(h):
    x_start = 0
    x_end = 2
    N = int((x_end - x_start) / h) + 1
    x_values = np.array([x_start + i * h for i in range(N)])  # Store x values
    A = np.zeros((N, N))
    b = np.zeros(N)

    # Boundary conditions
    A[0][0] = 1
    b[0] = 1  # y(0) = 1
    A[N - 1][N - 1] = 1
    b[N - 1] = 8  # y(2) = 8

    # Fill the matrix A and vector b
    for i in range(1, N - 1):
        x_i = x_start + i * h
        A[i][i - 1] = 1 / (h ** 2) - x_i / (2 * h)
        A[i][i] = -2 / (h ** 2) - x_i
        A[i][i + 1] = 1 / (h ** 2) + x_i / (2 * h)
        b[i] = 2 * x_i

    print("Matrix A:")
    print(A)
    print("Vector b:")
    print(b)

    # Solve the system of equations
    y_values = gauss_elimination(A, b)
    return x_values, y_values  # Return BOTH x and y

# Exercise 1
h = 0.5
x_values_ex1, y_values_ex1 = finite_difference_ex1(h)  # Save BOTH x and y
print(f"\nSolution y(x) for Exercise 1 with h={h}:")
for x, y in zip(x_values_ex1, y_values_ex1):
    print(f"x = {x:.2f}, y = {y:.6f}")

print("Exercise 1: Finite Difference Method calculation completed.\n")
   
# Description Exercise 2: 
# Ordinary Differential Equation (ODE)
# y'' + xy' - xy = 2x
# Boundary Conditions: y(0) = 1, y(2) = 8
# Use Finite Difference Method to solve for y(x) with step h = 0.01

# Exercise 2 Variable Description:
# h (float)                 : Step size for discretization (0.01)
# x_start (float)           : Starting point of domain (0)
# x_end (float)             : Ending point of domain (2)
# N (int)                   : Total number of grid points including boundaries
# x_values (numpy array)    : Array of x coordinates from 0 to 2
# y_values (numpy array)    : Solution values y(x) at each grid point
# A (numpy 2D array)        : Coefficient matrix for the system of linear equations
# b (numpy array)           : Right-hand side vector of the system
# L (numpy 2D array)        : Lower triangular matrix from LU decomposition
# U (numpy 2D array)        : Upper triangular matrix from LU decomposition
# x_i (float)               : Current x coordinate at interior point i
# x_values_ex2 (numpy array): Stored x coordinates for Exercise 2
# y_values_ex2 (numpy array): Stored solution values for Exercise 2

# Initialize variables
x_values_ex2 = None
y_values_ex2 = None

trigger2 = input("Type 'next2' to proceed to Exercise 2: ")
if trigger2.strip().lower() == "next2":
    print("Proceeding to Exercise 2: Finite Difference Method with h=0.01\n")
        
    def lu_decomposition(A):
        n = A.shape[0]
        L = np.zeros((n, n))
        U = np.zeros((n, n))

        for i in range(n):
            L[i][i] = 1
        
            # Compute U row
            for j in range(i, n):
                U[i][j] = A[i][j] - np.dot(L[i, :i], U[:i, j])
        
            # Compute L column
            for j in range(i + 1, n):
                L[j][i] = (A[j][i] - np.dot(L[j, :i], U[:i, i])) / U[i][i]

        return L, U
    
    def lu_solve(L, U, b):
        n = len(b)
        y = np.zeros(n)
        x = np.zeros(n)

        # Forward substitution
        for i in range(n):
            y[i] = b[i] - np.dot(L[i, :i], y[:i])

        # Backward substitution
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i][i]

        return x

    # Finite Difference Method for Exercise 2
    def finite_difference_ex2(h):
        x_start = 0
        x_end = 2
        N = int((x_end - x_start) / h) + 1
        x_values = np.array([x_start + i * h for i in range(N)])  # Store x values
        A = np.zeros((N, N))
        b = np.zeros(N)

        # Boundary conditions
        A[0][0] = 1
        b[0] = 1  # y(0) = 1
        A[N - 1][N - 1] = 1
        b[N - 1] = 8  # y(2) = 8

        # Fill the matrix A and vector b
        for i in range(1, N - 1):
            x_i = x_start + i * h
            A[i][i - 1] = 1 / (h ** 2) - x_i / (2 * h)
            A[i][i] = -2 / (h ** 2) - x_i
            A[i][i + 1] = 1 / (h ** 2) + x_i / (2 * h)
            b[i] = 2 * x_i
        
        # LU Decomposition
        L, U = lu_decomposition(A)
        
        # Solve the system of equations
        y_values = lu_solve(L, U, b)
        return x_values, y_values  # Return BOTH x and y
    
    h = 0.01
    x_values_ex2, y_values_ex2 = finite_difference_ex2(h)  # Save BOTH x and y
    print(f"Solution y(x) for Exercise 2 with h={h}:")
    print("(Showing every 10th point for brevity)")
    for i in range(0, len(y_values_ex2), 10):
        print(f"x = {x_values_ex2[i]:.2f}, y = {y_values_ex2[i]:.6f}")
    print("Exercise 2: Finite Difference Method calculation completed.\n")    
else:
    print("Exercise 2 skipped.\n")  

# Description Exercise 3:
# Plot the solution for y(x) for Exercise 1 and 2

# Exercise 3 Variable Description:
# x_values_ex1 (numpy array): x coordinates from Exercise 1 (h=0.5)
# y_values_ex1 (numpy array): Solution values from Exercise 1
# x_values_ex2 (numpy array): x coordinates from Exercise 2 (h=0.01)
# y_values_ex2 (numpy array): Solution values from Exercise 2
# common_x (list)           : List of x values for comparison [0, 0.5, 1.0, 1.5, 2.0]
# idx1 (int)                : Index in Exercise 1 arrays for comparison point
# idx2 (int)                : Index in Exercise 2 arrays for comparison point
# diff (float)              : Absolute difference between Exercise 1 and 2 solutions
# max_diff (float)          : Maximum difference across all comparison points

trigger3 = input("Type 'next3' to proceed to Exercise 3: ")
if trigger3.strip().lower() == "next3":
    if y_values_ex2 is None or x_values_ex2 is None:
        print("Error: Exercise 2 was not completed. Please run Exercise 2 first.")
    else:
        print("\n" + "=" * 80)
        print("EXERCISE 3: Plotting both solutions")
        print("=" * 80)
        
        plt.figure(figsize=(10, 6))
        plt.plot(x_values_ex1, y_values_ex1, 'bo-', linewidth=2, markersize=8, label='h = 0.5 (Gauss)')
        plt.plot(x_values_ex2, y_values_ex2, 'r-', linewidth=1, alpha=0.7, label='h = 0.01 (LU)')
        plt.xlabel('x')
        plt.ylabel('y(x)')
        plt.title("Finite Difference Solution: y'' + xy' - xy = 2x")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Comparison Analysis
        print("\n" + "=" * 80)
        print("COMPARISON ANALYSIS: Exercise 1 vs Exercise 2")
        print("=" * 80)
        
        print("\n1. METHOD COMPARISON:")
        print(f"   Exercise 1: Gauss Elimination with h = 0.5")
        print(f"   Exercise 2: LU Decomposition with h = 0.01")
        
        print("\n2. COMPUTATIONAL DETAILS:")
        print(f"   Exercise 1 - Total points: {len(x_values_ex1)} (including boundaries)")
        print(f"   Exercise 1 - Interior points: {len(x_values_ex1) - 2}")
        print(f"   Exercise 1 - Matrix size: {len(x_values_ex1)}×{len(x_values_ex1)}")
        print(f"   Exercise 2 - Total points: {len(x_values_ex2)} (including boundaries)")
        print(f"   Exercise 2 - Interior points: {len(x_values_ex2) - 2}")
        print(f"   Exercise 2 - Matrix size: {len(x_values_ex2)}×{len(x_values_ex2)}")
        
        print("\n3. ACCURACY COMPARISON AT COMMON POINTS:")
        print("   x\t\ty(h=0.5)\t  y(h=0.01)\t  Difference")
        print("   " + "-" * 60)
        common_x = [0, 0.5, 1.0, 1.5, 2.0]
        for x_val in common_x:
            idx1 = np.argmin(np.abs(x_values_ex1 - x_val))
            idx2 = np.argmin(np.abs(x_values_ex2 - x_val))
            diff = abs(y_values_ex1[idx1] - y_values_ex2[idx2])
            print(f"   {x_val:.1f}\t\t{y_values_ex1[idx1]:.6f}\t  {y_values_ex2[idx2]:.6f}\t  {diff:.6f}")
        
        print("\n4. OBSERVATIONS:")
        print(f"   • Smaller h (0.01) gives smoother curve with {len(x_values_ex2)} points")
        print(f"   • Larger h (0.5) gives coarser approximation with {len(x_values_ex1)} points")
        print(f"   • h = 0.01 provides higher accuracy but requires more computation")
        print(f"   • h = 0.5 is faster but less accurate (fewer points to solve)")
        print(f"   • Both methods satisfy boundary conditions: y(0)=1, y(2)=8")
        
        # Calculate maximum difference
        max_diff = 0
        for x_val in common_x:
            idx1 = np.argmin(np.abs(x_values_ex1 - x_val))
            idx2 = np.argmin(np.abs(x_values_ex2 - x_val))
            diff = abs(y_values_ex1[idx1] - y_values_ex2[idx2])
            max_diff = max(max_diff, diff)
        
        print(f"\n5. CONVERGENCE:")
        print(f"   Maximum difference at common points: {max_diff:.6f}")
        if max_diff < 0.01:
            print(f"   ✓ Both methods show good agreement (difference < 0.01)")
        else:
            print(f"   ! Refinement with smaller h improves accuracy")
        
        print("\n" + "=" * 80)
        print("Exercise 3: Plotting and comparison completed.")
else:
    print("Exercise 3 skipped.")