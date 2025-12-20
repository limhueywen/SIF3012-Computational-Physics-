# Program Name: Block 1.py
# Subject: SIF3012 Computational Physics
# Author: Lim Huey Wen
# Metric Number: 23005873
# email: 23005873@siswa.um.edu.my
# Date of Creation: Tuesday October 28th

# Description Exercise 1:
# Differential Equation: dy/dt = 2y(1-y)
# Initial Condition: y(0) = 0.73
# Euler Method 
# Calculate y(0.125) and y(0.25) 
# Step size: h = 0.125

# Variable Description Exercise 1:
# t (float): Independent variable (time)
# y0 (float): Initial value y(0)
# h (float): Step size 
# f (function): Function representing dy/dt
# y1 (float): Approximated value at t = 0.125
# y2 (float): Approximated value at t = 0.25

# Define the differential Equation

def f(t,y): 
    return 2*y*(1-y)

# Initial condition
y0 = 0.73
h = 0.125

# Calculate y(0.125)
y1 = y0 + h * f(0, y0)
print(f"y(0.125) ≈ {y1:.6f}")

# Calculate y(0.25)
y2 = y1 + h * f(0.125, y1)
print (f"y(0.25) ≈ {y2:.6f}")
print("Exercise 1: Manual Euler calculation completed.")
    
# Description Exercise 2:
# Euler Method Implementation in Python
# Differential Equation: dy/dt = 2y(1-y)
# Initial Condition: y(0) = 0.73
# Step size: h = 0.125
# Calculate y(10) using a Python function

# Variable Description Exercise 2:
# t (float): Independent variable (time)
# y0 (float): Initial value y(0)
# h (float): Step size
# f (function): Function representing dy/dt
# euler_method (function): Function to perform Euler's method
# t_end (float): The time at which to calculate y(t_end)
# y_final (float): Approximated value at t = t_end

trigger2 = input("Type 'next2' to proceed to Exercise 2: ")
if trigger2.strip().lower() == "next2":

    # Define the differential Equation
    def f(t,y):
        return 2 * y * (1-y)

    # Euler Method Function
    def euler_method(f, y0, h, t_end):
        t = 0.0
        y = y0
        while t < t_end: 
            y = y + h * f(t, y)
            t = t + h
        return y
    
    # Initial condition
    y0 = 0.73
    h = 0.125
    t_end = 10.0

    # Calculate y(10)
    y_final = euler_method (f, y0, h, t_end)
    print(f"y(10) with h(0.125) ≈ {y_final:.6f}")
    print("Exercise 2: Euler method implementation in Python completed.")
else: 
    print("Exercise 2 skipped.")

# Description Exercise 3:
# Euler Method with Smaller Step Size
# Differential Equation: dy/dt = 2y(1-y)
# Initial Condition: y(0) = 0.73
# Step size: h = 0.00125
# Calculate y(10) using a Python function with smaller step size

# Variable Description Exercise 3:
# t (float): Independent variable (time)
# y0 (float): Initial value y(0)
# h (float): Step size
# f (function): Function representing dy/dt
# euler_method (function): Function to perform Euler's method
# t_end (float): The time at which to calculate y(t_end)
# y_final_small_h (float): Approximated value at t = t_end with smaller step size

trigger3 = input("Type 'next3' to proceed to Exercise 3: ")
if trigger3.strip().lower() == "next3": 

    # Define the differential Equation
    def f(t, y):
        return 2 * y * (1 - y)

    # Euler Method Function
    def euler_method (f, y0, h, t_end): 
        t = 0.0
        y = y0
        while t < t_end: 
            y = y + h * f(t, y)
            t = t + h
        return y
    
    # Intial condition 
    y0 = 0.73
    h = 0.00125
    t_end = 10.0

    # Calculate y(10) with smaller step size
    y_final_small_h = euler_method(f, y0, h, t_end)
    print(f"y(10) with h(0.00125) ≈ {y_final_small_h:.6f}")
    print("Exercise 3: Euler method with smaller step size completed.") 
else:
    print("Exercise 3 skipped.")        

# Description Exercise 4:
# Plotting Euler Method Results for Exercise 2 and 3
# Differential Equation: dy/dt = 2y(1-y)
# Initial Condition: y(0) = 0.73
# Step sizes: h = 0.125 and h = 0.00125
# Plot y(t) from t=0 to t=10 for both step sizes

trigger4 = input("Type 'next4' to proceed to Exercise 4: ")
if trigger4.strip().lower() == "next4": 
    import numpy as np
    import matplotlib.pyplot as plt

    # Define the differential Equation
    def f(t, y):
        return 2 * y * (1 - y)              
    # Euler Method Function
    def euler_method(f, y0, h, t_end):
        t_values = np.arange(0, t_end + h, h)
        y_values = np.zeros(len(t_values))
        y = y0
        for i, t in enumerate(t_values):
            y_values[i] = y
            y = y + h * f(t, y)
        return t_values, y_values 

    # Initial condition 
    y0 = 0.73   
    t_end = 10.0

    # Calculate y(t) for h = 0.125
    h1 = 0.125              
    t_values1, y_values1 = euler_method(f, y0, h1, t_end)
    # Calculate y(t) for h = 0.00125
    h2 = 0.00125
    t_values2, y_values2 = euler_method(f, y0, h2, t_end)

    # Plotting the results
    plt.figure (figsize = (10, 6))
    plt.plot (t_values1, y_values1, label='h=0.125', color='black', linestyle='--')
    plt.plot (t_values2, y_values2, label='h=0.00125', color='blue')
    plt.title ("Exercise 4: Euler Method Results for Different Step Sizes")
    plt.xlabel ("Time t")
    plt.ylabel ("y(t)")
    plt.legend()
    plt.grid(True)

    print("Observation:")
    print("The plot shows that the coarse step (h = 0.125) produces a jagged, less accurate curve,")
    print("while the fine step (h = 0.00125) yields a smoother and more accurate approximation.")
    print("Both solutions approach y = 1 as t increases, but the finer step tracks the curve more precisely.")

    plt.show()
else:
    print("Exercise 4 skipped.")