# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 18:49:47 2025

Recap:
    
    1. list() in python and numpy array works the same way (as opposed to MATLAB),
    that you can't just say T_old = T', you have to create a new copy of it as T_old = T.copy()
    2. You have to calculate the iterative formula, T[x0]- not the whole formula
    3.Where you placed T_old = T.copy() is very important
    4. When you are dealing with numpy array, plotting in matplotlib requires flattening the array
    
@author: riasat
"""

'''
Version 1: Initial Code
'''
import numpy as np

# Define the scalars
L = 1
no_grids = 100
delta_x = L/no_grids

# Computational Domain
x = np.linspace(0,L,no_grids).reshape(1,100)

# Solution Array
T = np.zeros((1,no_grids)) # Don't forget double paranthesis


# Initial Condition
T[0,0] = 0
T[0,-1] = 1

# Indices

m,n = T.shape

while True:
    
    Told = T.copy()
    for i in range(1,no_grids-1): #because range goes up to- but not including n, that is, n-1
        T[0,i] = 1/2 * (T[0,i+1]+T[0,i-1])
        
    if np.sum(np.abs(Told-T)) < 1E-7:
        break

    
import matplotlib.pyplot as plt
plt.plot(x[0,:],T[0,:])

'''
Version 2: More Intuitive Code
'''
import numpy as np

# Define the scalars
L = 1
no_grids = 50
delta_x = L/no_grids

# Computational Domain
x = np.linspace(0,L,no_grids).reshape(1,no_grids)

# Solution Array
T = np.zeros((1,no_grids)) # Don't forget double paranthesis
Tnew = np.zeros((1,no_grids))
error = np.zeros((1,no_grids))

# Initial Condition
T[0,0] = 0
T[0,-1] = 1
Tnew[0, 0] = 0
Tnew[0, -1] = 1

# Indices
m,n = T.shape
iter = 0
while True:

    for i in range(1,no_grids-1): #because range goes up to- but not including n, that is, n-1
      
        Tnew[0,i] = 1/2 * (T[0,i+1]+T[0,i-1])

    error[0,:] = Tnew[0,:] - T[0,:]
    iter = iter + 1
    if np.sum(np.abs(error)) < 1E-7:
        break
    T = Tnew.copy()
    

import matplotlib.pyplot as plt
plt.plot(x[0,:],Tnew[0,:], 'gx--', linewidth = 2, markersize = 10)
plt.grid(True, color = 'k')

plt.xlabel('Position', size = 20)
plt.ylabel('Temperature',size = 20)

plt.title('T(x)')
plt.show()