# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 02:16:41 2025
    2D Convection-Diffusion Problem
    1. Very very revealing about 2D domain. I need to explain it in detail. 
    See, even if you are trying to simulate real-world 2D square domain where
    your top side of the square is top domain, bottom side of square is bottom domain,
    when you are iterating, remember, your iteration direction in the y direction is
    -ve in real axis system, right? 
    Therefore, your North side = [i-1,j] and South side = [i+1,j]
    
    This did not cause any issue in 2D Diffusion case where you had only top boundary
    I made a mistake there. Because I have wrriten North side = [i+1,j] and 
    South side = [i-1,j] thinking of real axis.
    But in my computational domain, I went from top to bottom and I am flipping
    real axis in y direction, hence, my coefficient for north and south will also flip
@author: riasat
"""
#%% import necessary library
import numpy as np
import matplotlib.pyplot as plt
#%% define scalar
L = 1
N = 51 # no of grid points
delta = L/(N-1)
rho = 1 #kg/m^3
u = 1 #m/s
F = rho * u 
gamma = 0.1 #kg/(ms)
D = gamma/delta
epsilon = 1.E-8
counter = 0
Pe = (u*delta)/gamma
print(f'Peclet Number is, Pe = {Pe}')
#%% define the grid and boundary condition
T = np.zeros((N,N))
T[0,:] = 1 # top side
T[:,0] = 1 # left side
Tnew = np.zeros((N,N))
Tnew[0, :] = 1      # Top boundary
Tnew[:, 0] = 1      # left boundary
# define the vectors
errorMat = np.zeros((N,N))
errorAbs = 1
errorVector = []
iteration = []
while errorAbs > epsilon:
    for i in range(1, N-1):
        for j in range(1,N-1):
            Aw = D + F/2
            Ae = D - F/2
            An = D - F/2
            As = D + F/2
            Ap = Ae + Aw + An + As
            Tnew[i, j] = (Ae*T[i,j+1] + Aw*T[i,j-1] + An*T[i-1,j] + As*T[i+1,j])/Ap
    
    errorMat = Tnew - T
    errorAbs = np.sum(np.abs(errorMat[:,:]))
    errorVector.append(errorAbs)
    T = Tnew.copy()
    iteration.append(counter)
    counter = counter + 1
    if counter%100 == 0:
        print(f'We are at iteration level: {counter} and Error is at: {errorAbs: .4e}' )
#%% Plotting
Lx = np.arange(N) * delta
Ly = L - np.arange(N) * delta
[X, Y] = np.meshgrid(Lx,Ly)
plt.contourf(X,Y,Tnew,12)
plt.grid(True,color ='k')
plt.title('Steady-State 2D Temperature Field')
plt.colorbar(orientation = 'vertical')
plt.show()