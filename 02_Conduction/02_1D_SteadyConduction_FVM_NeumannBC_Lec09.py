# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 01:44:15 2025

Recap:
    1. In this video, we just employed Neuman BC on the LHS in FVM
    2. Since it's FVM, I employed delta_x/2
    3. Be careful of "Tnew[0,i] = ((Ae * T[0,i+1]+Aw * T[0,i-1]))/Ap" because for leftmost node,
    when i = 0, if Aw is not 0, then it will direct to wrong node.
    4. For some reason, even though the values are alright for Tnew, the graph was coming out bad,
    so i just put ylim on it and some user suggested "plt.axis" thing which is commented out
    
@author: riasa
"""

import numpy as np

# Define the scalars
L = 1
no_grids = 100
delta_x = L/no_grids
k = 0.1
A = 0.001

# Computational Domain
x = np.linspace(0,L,no_grids).reshape(1,no_grids)

# Solution Array
T = np.zeros((1,no_grids)) # Don't forget double paranthesis
Tnew = np.zeros((1,no_grids))
error = np.zeros((1,no_grids))

# Initial Condition
T[0,0] = 0 # not necessary due to Neuman BC
T[0,-1] = 1

Tnew[0, -1] = 1

# Indices
m,n = T.shape
iter = 0
while True:

    for i in range(0,no_grids-1): #because range goes up to- but not including n, that is, n-1
        Aw = (k*A)/(delta_x/2)
        Ae = (k*A)/(delta_x/2)
        if i == 0:
            Aw = 0
        Ap = Aw + Ae
        Tnew[0,i] = ((Ae * T[0,i+1]+Aw * T[0,i-1]))/Ap

    error[0,:] = Tnew[0,:] - T[0,:]
    iter = iter + 1
    if np.sum(np.abs(error)) < 1E-8:
        break
    T = Tnew.copy()
    

import matplotlib.pyplot as plt
plt.plot(x.flatten(),Tnew.flatten(), 'gx--', linewidth = 2, markersize = 10)
plt.grid(True, color = 'k')
plt.ylim([0, 1]) # I added this line
plt.xlabel('Position', size = 20)
plt.ylabel('Temperature',size = 20)

plt.title('T(x)')
#plt.axis([None, None, 0, 1]) # From someone's comment
plt.show()