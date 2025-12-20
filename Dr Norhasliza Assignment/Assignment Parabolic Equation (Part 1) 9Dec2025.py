# Program Name: Assignment Parabolic Equation (Part 1).py
# Subject: SIF3012 Computational Physics
# Author: Lim Huey Wen
# Matric Number: 23005873
# email: 23005873@siswa.um.edu.my
# Date of Creation: Tuesday December 9th

# Description of the program:
# Plot graph using pandas module for steady and non-steady state
# Import data from "C:\Users\User\Downloads\steady_vs_nonsteady.xlsx"
# Equation used: T_u(t) = 80 * exp(-0.3*t) + 20

import pandas as pd 
import matplotlib.pyplot as plot 
import numpy as np

# Read data from excel file 

data = pd.read_excel("C:\\Users\\User\\Downloads\\steady_vs_nonsteady.xlsx")

# Extract time and temperature columns
time = data['Time (s)']
steady_temp = data['Steady State Temperature (°C)']
nonsteady_temp = data['Non-Steady State Temperature (°C)']
print(data)

# Plotting the data 
plot.figure(figsize=(10,6))
plot.plot(time, nonsteady_temp, color='blue', linewidth=2, label='Non-Steady State')
plot.plot(time, steady_temp, color='red', linestyle='--', linewidth=2, label='Steady State')
plot.text(2, 85, '$T_u(t) = 80e^{-0.3t}+20$', color='blue', fontsize=12, ha='center')
plot.text(8, 54, '$T=50^\circ C$', color='red', fontsize=12, ha='center')
plot.xlabel('Time (s)', fontsize=14, fontweight='bold')
plot.ylabel('Temperature (°C)', fontsize=14, fontweight='bold')
plot.title('Steady vs Non-Steady State Temperature', fontsize=16, fontweight='bold')
plot.legend(fontsize=12, loc='best', frameon=True, shadow=True)
plot.savefig('Steady_vs_Nonsteady_temperature.png', dpi=300)
plot.show()
