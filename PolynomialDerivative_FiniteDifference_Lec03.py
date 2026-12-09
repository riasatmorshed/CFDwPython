# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 17:01:15 2025
Recap of this video:
    
    1. How to Run Spyder
    2. How to define polynomial in numpy
    3. How to calculate derivative in numy - polyder()
    4. How to "evaluate" a function in numpy - polyval()
    5. Evaluate various differencing scheme
@author: riasat
"""
# import the module

import numpy as np

# define scalar
a = 1
anum = np.int32(1)

# define float
b = 0.1
bnum = np.float64(0.1)

# Array
c = [1,2,3]
cnum = np.array([1,2,3])

# arrays float
d = [1.1, 1.2, 3.2]
dnum = np.array([1.1, 1.2, 3.2])

# Polynomial
poly_coeff = np.array([-4, 7, -3, 9])
# Polynomial Derivative
derivative = np.polyder(poly_coeff)
#confirming
print('Derivative of Polynomial is: ', derivative)

# analytical result at x = 0
poly_eval = np.polyval(derivative,0)
print('Theoretical Derivative is: ', poly_eval)

# Ctrl+L  to clear the console 

# Forward differencing
x0 = 0.0
h = np.float64(0.25)
der_forward = (np.polyval(poly_coeff, x0+h) - np.polyval(poly_coeff, x0))/h

# Backward differencing
h = np.float64(0.25)
der_backward = (np.polyval(poly_coeff, x0) - np.polyval(poly_coeff, x0-h))/h

# Central differencing
h = np.float64(0.25)
der_central = (np.polyval(poly_coeff, x0+h) - np.polyval(poly_coeff, x0-h))/(2*h)

print('Result from Forward Differencing', der_forward)
print('Result from Backward Differencing', der_backward)
print('Result from Central Differencing', der_central)