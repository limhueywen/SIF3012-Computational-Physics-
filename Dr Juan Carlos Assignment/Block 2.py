# Program Name: Block 2.py
# Subject: SIF3012 Computational Physics
# Author: Lim Huey Wen
# Metric Number: 23005873
# email: 23005873@siswa.um.edu.my
# Date of Creation: Tuesday October 28th

# Description Exercise 1:
# Ordinary Differential Equation (ODE) 
# y'' + xy' - xy = 2x
# Boundary Conditions: y(0) = 1, y(2) = 8
# Convert 2nd ODE into two 1st ODEs
# h = 0.1 to solve for y(x)

# Variable Description Exercise 1:
# x (float): Independent variable
# y1 (float): First dependent variable representing y 
# y2 (float): Second dependent variable representing y'
# h (float): Step size 
# f1 (function): Function representing dy1/dx
# f2 (function): Function reprensenting dy2/dx
# x_values (list): List to store x values 
# y1_values (list): List to store y1 values
# y2_values (list): List to store y2 values
# y_target (float): Boundary condition at y(2) used in the shooting method
# guess1, guess2 (float): Initial guesses for y2(0) in the shooting method

import numpy as np
import matplotlib.pyplot as plt

# Define the system of 1st ODEs 
def f1 (x, y1, y2):
    return y2
def f2 (x, y1, y2): 
    return 2 * x - x * y2 + x * y1

# Initial conditions
x0 = 0
y1_0 = 1
y2_0 =0
h = 0.1
x_end = 2.0

# Euler method to solve the system of ODEs
def euler_system(f1, f2, x0, y1_0, y2_0, h, x_end):
    x_values = [x0]
    y1_values = [y1_0]
    y2_values = [y2_0]

    x = x0
    y1 = y1_0
    y2 = y2_0

    while x < x_end: 
        dy1 = f1(x, y1, y2)
        dy2 = f2(x, y1, y2)

        y1 += h * dy1
        y2 += h * dy2
        x += h

        x_values.append (x)
        y1_values.append (y1)
        y2_values.append (y2)

    return x_values, y1_values, y2_values

# Shooting method to adjust y2(0) to meet boundary condition at y(2)
def shooting_method(guess, target, x0, y1_0, h, x_end):
    # Initial guess for y2(0)

    guess1 = 0.0
    guess2 = 6.0

    # First Integration
    x_values, y1_values, y2_values = euler_system(f1, f2, x0, y1_0, guess1, h, x_end)
    y_end1 = y1_values[-1]  

    # Second Integration
    x_values, y1_values, y2_values = euler_system(f1, f2, x0, y1_0, guess2, h, x_end)
    y_end2 = y1_values[-1]

    # Secant Method to find better guess
    for _ in range(10): 
        guess_new = guess2 + (target - y_end2) * (guess2 - guess1) / (y_end2 - y_end1)

        x_values, y1_values, y2_values = euler_system(f1, f2, x0, y1_0, guess_new, h, x_end)
        y_end_new = y1_values[-1]

        if abs(y_end_new - target) < 1e-6:
            break

        guess1, y_end1 = guess2, y_end2
        guess2, y_end2 = guess_new, y_end_new
    return x_values, y1_values

# Run the shooting method 

y_target = 8
x_values, y1_values = shooting_method(0.0, y_target, x0, y1_0, h, x_end)

# Print the results
for x, y1 in zip(x_values, y1_values):
    print(f"x: {x:.2f}, y(x): {y1:.6f}")
print("Exercise 1: Shooting method Euler calculation completed.")

# Description Exercise 2:
# Plot the solution y(x) obtained from Exercise 1   

# Variable Description Exercise 2:
# x_values (list): List of x values from the shooting method
# y1_values (list): List of y(x) values from the shooting method

trigger2 = input ("Type 'next2' to proceed to Exercise 2:")
if trigger2.strip().lower() == "next2":
    print("Proceeding to Exercise 2: Plotting the solution.")
    # Plot the results
    plt.plot(x_values, y1_values, label='y(x) from Shooting Method', color='blue', marker='o', markersize=4)
    plt.title('Solution of ODE using Shooting Method with Euler')
    plt.xlabel('x')
    plt.ylabel('y(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

else:
    print("Exercise 2 skipped.")
    exit()  
