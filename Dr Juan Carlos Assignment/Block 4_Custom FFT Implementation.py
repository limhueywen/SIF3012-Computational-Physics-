# Program Name      : Block 4.py
# Subject           : SIF3012 Computational Physics
# Author            : Lim Huey Wen
# Metric Number     : 23005873
# email             : 23005873@siswa.um.edu.my
# Date of Creation  : Tuesday November 20th, 2025

# Description Exercise 1
# This program demonstrates the use of FFT (Fast Fourier Transform) to de-noise a composite signal.
# f(t) = sin(2πf1t) + sin(2πf2t) 
# Frequency components f1 = 50 Hz and f2 = 120 Hz
# Compute the functions from x = 0 to x = 0.25
# Steps: 0.001
# Add a certain amount of white gaussian noise to the signal

# Variable Description for Exercise 1: 
# t         : time array 
# f1        : Frequency component 1
# f2        : Frequency component 2
# y         : original signal 
# y_noise   : noisy signal 
# y_filtered: filtered signal 
# N         : number of sample points  

# Figure 1 Description:
# FFT-based de-noising process
# Top Plot      : Noisy signal from two sine waves.
# Middle Plot   : FFT reveals dominant frequency peaks.
# Bottom Plot   : Signal recovered via inverse FFT after filtering noise.

import numpy as np
import matplotlib.pyplot as plt

def compute_dft(x): 
    N = len(x)
    X = np.zeros(N, dtype=complex)

    for k in range(N): 
        for n in range(N): 
            angle = -2 * np.pi * k * n / N
            X[k] += x[n] * np.exp(1j * angle)
    return X

def my_fft(x): 
    N = len(x)

    # Base case: Use DFT for small N
    if N <= 32:
        return compute_dft(x)

    # Split into even and odd indexed samples    
    x_even = my_fft(x[0::2])
    x_odd = my_fft(x[1::2])

    # Twiddle factors
    k = np.arange(N // 2)
    W = np.exp(-2j * np.pi * k / N)

    # Combine using butterfly operation
    X = np.zeros(N, dtype=complex)
    X[:N // 2] = x_even + W * x_odd
    X[N // 2:] = x_even - W * x_odd

    return X

def my_ifft(X):
    N = len(X)
    X_conj = np.conj(X)
    x_temp = my_fft(X_conj)
    x = np.conj(x_temp) / N
    return x

def compute_frequencies(N, dt):
    df = 1.0 / (N * dt)
    freq = np.arange(N) * df
    return freq 

print("=" * 80)
print("Exercise 1: Generating Original and Noisy Signals")
print("=" * 80)

# Parameters
f1 = 50         # First frequency (Hz)
f2 = 120        # Second frequency (Hz) 

# Time array: 0 to 0.25 seconds with step 0.001
t = np.arange(0, 0.25, 0.001)
N = len(t)
dt = t[1] - t[0]

print(f"Frequency: {f1} Hz")
print(f"Frequency: {f2} Hz")
print(f"Number of samples: {N}")
print(f"Time step: {dt:.6f} seconds")

# Generate clean signal: f(t) = sin(2πf1t) + sin(2πf2t)
y = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

# Add white Gaussian noise
np.random.seed(42)
noise = np.random.normal(0, 1, size=N)
y_noise = y + noise

# Plot Exercise 1: Clean vs Noisy
plt.figure(figsize=(11, 3))
plt.plot(t, y, 'k-', linewidth=1.5, label='Clean')
plt.plot(t, y_noise, 'r-', linewidth=0.8, alpha=0.7, label='Noisy')
plt.xlim(0, 0.25)       
plt.ylim(-5, 5)
plt.xlabel('Time [s]', fontsize=12)
plt.ylabel('f', fontsize=12)
plt.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.show()

print("\nExercise 1: Clean and noisy signals plotted")

# Exercise 2: Compute FFT and Plot Power Spectrum 

trigger2 = input("\nType 'next2' to proceed to Exercise 2: ")
if trigger2.strip().lower() == "next2":
    print("\n" + "=" * 80)
    print("EXERCISE 2: FFT Computation and Power Spectrum")
    print("=" * 80)
    
    # Pad to power of 2 for efficient FFT
    N_padded = 2**int(np.ceil(np.log2(N)))
    y_noise_padded = np.pad(y_noise, (0, N_padded - N), mode='constant')
    
    print(f"Computing FFT (padded to {N_padded} points)...")
    
    # Compute FFT using custom function
    Y_noisy = my_fft(y_noise_padded)
    
    # Compute frequencies
    freq = compute_frequencies(N_padded, dt)
    
    # Compute Power Spectral Density: PSD = |FFT|²
    PSD_noisy = np.abs(Y_noisy) ** 2
    
    print(f"✓ FFT computed using even/odd split method")
    
    # Filter: keep only frequencies near 50 Hz and 120 Hz
    tolerance = 2  # Hz
    mask = (np.abs(freq - f1) < tolerance) | (np.abs(freq - f2) < tolerance)
    
    # Apply filter
    Y_filtered = np.zeros_like(Y_noisy)
    Y_filtered[mask] = Y_noisy[mask]
    PSD_filtered = np.abs(Y_filtered) ** 2
    
    print(f"✓ Filter applied: keeping frequencies ±{tolerance} Hz around {f1} Hz and {f2} Hz")
    
    # Plot for Exercise 2: Power Spectral Density
    plt.figure(figsize=(11, 3.5))
    plt.plot(freq, PSD_noisy, 'r-', linewidth=1, alpha=0.7, label='Noisy')
    plt.plot(freq, PSD_filtered, 'b-', linewidth=2, label='Filtered')
    plt.xlim(0, 500)
    plt.ylim(0, np.max(PSD_filtered) * 1.2)
    plt.xlabel('Frequency [Hz]', fontsize=12)
    plt.ylabel('PSD', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.show()
    
    print("\nExercise 2 Completed: FFT and Power Spectrum Plotted.")
    print("=" * 80)
else:
    print("Skipping Exercise 2 and Exercise 3.")
    exit()

# Exercise 3: Inverse FFT and Signal Recovery

trigger3 = input("\nType 'next3' to proceed to Exercise 3: ")
if trigger3.strip().lower() == "next3":
    print("\n" + "=" * 80)
    print("EXERCISE 3: Inverse FFT and Signal Recovery")
    print("=" * 80)
    
    # Inverse FFT to recover signal
    y_filtered_padded = my_ifft(Y_filtered).real
    
    # Remove padding
    y_filtered = y_filtered_padded[:N]
    
    # Calculate error
    mse = np.mean((y - y_filtered)**2)
    print(f"✓ Signal recovered using custom IFFT")
    print(f"✓ Mean Squared Error: {mse:.6f}")
    
    # Plot for Exercise 3: Clean vs Filtered
    plt.figure(figsize=(11, 3))
    plt.plot(t, y, 'k-', linewidth=1.5, label='Clean')
    plt.plot(t, y_filtered, 'b-', linewidth=1.5, alpha=0.8, label='Filtered')
    plt.xlim(0, 0.25)
    plt.ylim(-5, 5)
    plt.xlabel('Time [s]', fontsize=12)
    plt.ylabel('f', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    plt.show()
    
    print("\nExercise 3 Completed: Clean and Filtered Signals Compared.")
    print("=" * 80)

    # Combine Figure 

    print("\nGenerating combined figure (all 3 plots)...")
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 9))
    
    # Top: Clean vs Noisy
    ax1.plot(t, y, 'k-', linewidth=1.5, label='Clean')
    ax1.plot(t, y_noise, 'r-', linewidth=0.8, alpha=0.7, label='Noisy')
    ax1.set_xlim(0, 0.25)
    ax1.set_ylim(-5, 5)
    ax1.set_ylabel('f', fontsize=13)
    ax1.legend(loc='upper right', fontsize=11)
    ax1.tick_params(labelsize=11)
    
    # Middle: PSD
    ax2.plot(freq, PSD_noisy, 'r-', linewidth=1, alpha=0.7, label='Noisy')
    ax2.plot(freq, PSD_filtered, 'b-', linewidth=2, label='Filtered')
    ax2.set_xlim(0, 500)
    ax2.set_ylim(0, np.max(PSD_filtered) * 1.2)
    ax2.set_xlabel('Frequency [Hz]', fontsize=13)
    ax2.set_ylabel('PSD', fontsize=13)
    ax2.legend(loc='upper right', fontsize=11)
    ax2.tick_params(labelsize=11)
    
    # Bottom: Clean vs Filtered
    ax3.plot(t, y, 'k-', linewidth=1.5, label='Clean')
    ax3.plot(t, y_filtered, 'b-', linewidth=1.5, alpha=0.8, label='Filtered')
    ax3.set_xlim(0, 0.25)
    ax3.set_ylim(-5, 5)
    ax3.set_xlabel('Time [s]', fontsize=13)
    ax3.set_ylabel('f', fontsize=13)
    ax3.legend(loc='upper right', fontsize=11)
    ax3.tick_params(labelsize=11)
    
    plt.tight_layout()
    plt.show()
else: 
    print("Skipping Exercise 3.")

