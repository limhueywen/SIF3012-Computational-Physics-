# Program Name: Matrices.py
# Subject: SIF3012 Computational Physics
# Author: Lim Huey Wen
# Matric Number: 23005873
# email: 23005873@siswa.um.edu.my
# Date of Creation: Tuesday December 16th

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

# Define matrix A and B
A = np.array([[21.0, 67.0, 88.0, 73.0],
             [76.0, 63.0, 7.0, 20.0],
             [0.0, 85.0, 56.0, 54.0],
             [19.3, 43.0, 30.2, 29.4]])

B = np.array([141.0, 109.0, 218.0, 93.7])

# Backward Substitution (Ux = b)
def backward_substitution (U, b):
    n = U.shape[0]
    x = np.zeros(n)
    for i in range (n-1, -1, -1): 
        x[i] = (b[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x

# Forward Substitution (Lx = b)
def forward_substitution (L, b):
    n = L.shape[0]
    x = np.zeros(n)
    for i in range (n): 
        x[i] = (b[i] - np.dot(L[i, :i] , x[:i])) / L[i, i]
    return x

# LU Decomposition solver 

def lu_solver(A, b):
    lu, piv = lu_factor(A)
    x = lu_solve((lu, piv), b)
    return x

# Gaussian Elimination Solver 
def gaussian_elimination_solve(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = A.shape[0]

    for k in range(n - 1):
        pivot = k + np.argmax(np.abs(A[k:, k]))
        if pivot != k:
            A[[k, pivot]] = A[[pivot, k]]
            b[[k, pivot]] = b[[pivot, k]]
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            A[i, k:] -= m * A[k, k:]
            b[i] -= m * b[k]

    return backward_substitution(A, b)

# Numpy dense Solver
x_np = np.linalg.solve (A, B)

# Scipy Sparse Solver
A_csr = csr_matrix (A)
x_sp = spsolve (A_csr, B)

# Results

print ("LU Decomposition Solution:", lu_solver(A, B))
print ("Gaussian Elimination Solution:", gaussian_elimination_solve(A, B))
print ("Numpy Dense Solver Solution:", x_np)
print ("Scipy Sparse Solver Solution:", x_sp)   