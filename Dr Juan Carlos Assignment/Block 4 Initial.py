# Program Name      : Block 4.py
# Subject           : SIF3012 Computational Physics
# Author            : Lim Huey Wen
# Metric Number     : 23005873
# email             : 23005873@siswa.um.edu.my
# Date of Creation  : Tuesday November 4th, 2025
# Date of Modification: Wednesday November 20th, 2025

# Description Exercise 1
# This program demonstrates the use of FFT (Fast Fourier Transform) to de-noise a composite signal.
# f(t) = sin(2πf1t) + sin(2πf2t) 
# Frequency components f1 = 50 Hz and f2 = 120 Hz
# Compute the functions from x = 0 to x = 0.25 in steps of 0.001
# Add white gaussian noise to the signal

# Variable Description: 
# t         : time array 
# f1        : Frequency component 1 (50 Hz)
# f2        : Frequency component 2 (120 Hz)
# y         : original clean signal 
# y_noise   : noisy signal (clean + white Gaussian noise)
# Y_noisy   : FFT of noisy signal
# Y_filtered: filtered FFT (keeping only 50 Hz and 120 Hz)
# y_filtered: recovered signal after inverse FFT
# freq      : frequency array
# PSD       : Power Spectral Density

import numpy as np
import matplotlib.pyplot as plt

# Parameters
f1 = 50         # First frequency (Hz)
f2 = 120        # Second frequency (Hz)

# Time array: 0 to 0.25 seconds with step 0.001
t = np.arange(0, 0.25, 0.001)
N = len(t)
dt = t[1] - t[0]

print("Exercise 1: Generating signals")
print(f"  Frequencies: {f1} Hz and {f2} Hz")
print(f"  Time range: 0 to {t[-1]:.2f} seconds")
print(f"  Samples: {N}")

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
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

print("  ✓ Clean and noisy signals plotted\n")

# Exercise 2: FFT and filtering
trigger2 = input("Type 'next2' to proceed to Exercise 2: ")
if trigger2.strip().lower() == "next2":
    print("\nExercise 2: Computing FFT and filtering")
    
    # Compute FFT of noisy signal
    Y_noisy = np.fft.fft(y_noise)
    freq = np.fft.fftfreq(N, d=dt)
    
    # Power Spectral Density
    PSD_noisy = np.abs(Y_noisy) ** 2
    
    # Filter: keep only frequencies near 50 Hz and 120 Hz
    tolerance = 10  # Hz
    mask = (np.abs(freq - f1) < tolerance) | (np.abs(freq - f2) < tolerance)
    
    Y_filtered = np.zeros_like(Y_noisy)
    Y_filtered[mask] = Y_noisy[mask]
    PSD_filtered = np.abs(Y_filtered) ** 2
    
    print(f"  Filtering: keeping frequencies within ±{tolerance} Hz of {f1} Hz and {f2} Hz")
    print(f"  Frequency components retained: {np.sum(mask)}/{N}")
    
    # Plot Exercise 2: Power Spectral Density
    plt.figure(figsize=(11, 3.5))
    plt.plot(freq, PSD_noisy, 'r-', linewidth=1, alpha=0.7, label='Noisy')
    plt.plot(freq, PSD_filtered, 'b-', linewidth=2, label='Filtered')
    plt.xlim(0, 500)
    plt.ylim(0, np.max(PSD_filtered) * 1.2)
    plt.xlabel('Frequency [Hz]', fontsize=12)
    plt.ylabel('PSD', fontsize=12)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
    
    print("  ✓ FFT computed and power spectrum plotted\n")
else:
    print("Exercise 2 skipped.")
    exit()

# Exercise 3: Inverse FFT and signal recovery
trigger3 = input("Type 'next3' to proceed to Exercise 3: ")
if trigger3.strip().lower() == "next3":
    print("\nExercise 3: Inverse FFT and signal recovery")
    
    # Inverse FFT to recover filtered signal
    y_filtered = np.fft.ifft(Y_filtered).real
    
    # Calculate error
    mse = np.mean((y - y_filtered)**2)
    print(f"  Mean Squared Error: {mse:.6f}")
    
    # Plot Exercise 3: Clean vs Filtered
    plt.figure(figsize=(11, 3))
    plt.plot(t, y, 'k-', linewidth=1.5, label='Clean')
    plt.plot(t, y_filtered, 'b-', linewidth=1.5, alpha=0.8, label='Filtered')
    plt.xlim(0, 0.25)
    plt.ylim(-5, 5)
    plt.xlabel('Time [s]', fontsize=12)
    plt.ylabel('f', fontsize=12)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
    
    print("  ✓ Signal recovered and compared\n")
    
    # Combined figure (all 3 plots)
    print("Generating combined figure...")
    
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
    
    print("All exercises completed successfully!")
    print(f"Final MSE: {mse:.6f}")
else:
    print("Exercise 3 skipped.")