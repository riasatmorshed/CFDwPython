# -*- coding: utf-8 -*-
"""
Created on Wed Aug 20 04:08:26 2025
    2D Unsteady Diffusion Problem
@author: riasat
"""


# import necessary library
import numpy as np

# define scalar
L = 1
N = 51
h = L/(N-1)
epsilon = 1.E-8
counter = 0
dt = 0.0001

# define the grid and boundary condition
T = np.zeros((N,N))
T[0,:] = 1
Tnew = np.zeros((N,N))
Tnew[0, :] = 1      # Top boundary
# define the vectors

errorMat = np.zeros((N,N))
errorAbs = 1
errorVector = []
time = []
while errorAbs > epsilon:
    for i in range(1, N-1):
        for j in range(1,N-1):
            Tnew[i, j] = T[i,j]+dt/(h**2)*(T[i+1,j]+T[i-1,j]+T[i,j+1]+T[i,j-1]
                                           -4*T[i,j])
    errorMat = Tnew - T
    errorAbs = np.sum(np.abs(errorMat[:,:]))
    errorVector.append(errorAbs)
    T = Tnew.copy()
    time.append(counter*dt)
    counter = counter + 1

import matplotlib.pyplot as plt

x = 1 # x domain length
y = 1 # y domain length
Lx = np.linspace(0,x,N)
Ly = L - np.linspace(0,y,N)
[X, Y] = np.meshgrid(Lx,Ly)

plt.contourf(X,Y,Tnew,12)
plt.grid(True,color ='k')
plt.title('Steady-State 2D Temperature Field')
plt.colorbar(orientation = 'vertical')
plt.show()