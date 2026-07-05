# -*- coding: utf-8 -*-
"""
Created on Sat Aug 16 08:32:33 2025
    1D Diffusion Code
@author: riasat
"""
import numpy as np
import matplotlib.pyplot as plt
#%% Domain: 1D
L = 1
N = 51
x = np.linspace(0,L,N)
h = L/(N-1) # or alternatively, L/(N-1)
#%% Define Constants
rho = 1 #kg/m^3
u = 50 #m/s
F = rho * u 
gamma = 0.1 #kg/(ms)
D = gamma/h
epsilon = 1.e-8
#%% Initialize solution vector
phi_up = np.zeros((1,N))
phi_up[0,0] = 100
phi_up[0,-1] = 500

error_up = 1
errorVec_up = []
iteration_up = []
counter_up = 0
#%% Solution
while error_up>epsilon:
    phi_up_old = phi_up.copy()
    for i in range(1,N-1):
        aE = D + max(0,-F)
        aW = D + max(F,0)
        aP = aW + aE
        phi_up[0,i] = (1/aP) * (aE*phi_up[0,i+1]+aW*phi_up[0,i-1])
    temp = phi_up-phi_up_old
    error_up = np.sum(np.abs(temp[0,:]))
    errorVec_up.append(error_up)
    counter_up = counter_up + 1
    iteration_up.append(counter_up)

#%% Plotting
# Solution
plt.plot(x.flatten(),phi_up.flatten(),'gx--',linewidth = 2, markersize = 10, label='Upwind')
#plt.plot(x.flatten(),phi.flatten(),'ro-',linewidth = 2, markersize = 10, label='CentralDifference')
plt.legend()
# Residual 
#plt.semilogy(iteration,errorVec)