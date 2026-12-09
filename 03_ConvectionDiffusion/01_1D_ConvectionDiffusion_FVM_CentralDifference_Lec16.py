# -*- coding: utf-8 -*-
"""
Created on Sat Aug 16 04:48:55 2025
    1. From now on, always use h = L/(N-1) and then, x_domain = np.linspace(0,L,N). Makes
    sense, right?
    2. I forgot that phi_old = phi.copy() thing
    3. Remember you are using L1 norm here for error calculation
    4. You can always watch Tanmay's video for more refinement on the script
@author: riasat
"""

import numpy as np
import matplotlib.pyplot as plt
#%% Domain: 1D
L = 1
N = 50
x = np.linspace(0,L,N)
h = x[1] - x[0] # or alternatively, L/(N-1)
#%% Define Constants
rho = 1 #kg/m^3
u = 0.5 #m/s
F = rho * u 
gamma = 0.1 #kg/(ms)
D = gamma/h
epsilon = 1.e-8
#%% Initialize solution vector
phi = np.zeros((1,N))
phi[0,0] = 100
phi[0,-1] = 500
#Analytical
phi_analyt = np.zeros((1,N))
phi_analyt[0,0] = 100
phi_analyt[0,-1] = 500
error = 1
errorVec = []
iteration = []
counter = 0
#%% Solution
while error>epsilon:
    phi_old = phi.copy()
    for i in range(1,N-1):
        aE = D - F/2
        aW = D + F/2
        aP = aW + aE
        phi[0,i] = (1/aP) * (aE*phi[0,i+1]+aW*phi[0,i-1])
    temp = phi-phi_old
    error = np.sum(np.abs(temp[0,:]))
    errorVec.append(error)
    counter = counter + 1
    iteration.append(counter)
# Analytical solution
for i in range(1,N-1):
    temp1 = np.exp((rho*u*x[i])/gamma)
    temp2= np.exp((rho*u*L)/gamma)
    phi_analyt[0,i] = (phi_analyt[0,-1]-phi_analyt[0,0])*((temp1-1)/(temp2-1))+phi_analyt[0,0]
#%% Plotting
# Solution
plt.plot(x.flatten(),phi.flatten(),'gx--',linewidth = 2, markersize = 10, label='Numerical')
plt.plot(x.flatten(),phi_analyt.flatten(),linestyle='-.', label='Anlytical')
plt.legend()
# Residual 
#plt.semilogy(iteration,errorVec)