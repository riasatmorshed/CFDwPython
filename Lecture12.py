# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 04:06:00 2025

Recap:
    1. I made a mistake not "enforcing" BC on Tnew on each loop iteration
    2. Tanmay made a very good point on subtracting "L-np.linspace(0,y,N)" 
    3. Tanmay showed iteration convergance plotting and used plt.figure(10) something similar to
    matlab so that figure(10) has a name can be called out by that name.
    Except for that. everything seems fine
    4. Why Aw,Ae,An,As calculation should have "delta"- not "delta/2"!
@author: riasa
"""

# import necessary library
import numpy as np

# define scalar
L = 1
N = 20
k = 0.1
A = 0.001
delta = L/N
epsilon = 1.E-8
counter = 0

# define the grid and boundary condition
T = np.zeros((N,N))
T[0,:] = 1

# define the vectors
Tnew = np.zeros((N,N))
errorMat = np.zeros((N,N))
errorAbs = 1
errorVector = []

while errorAbs > epsilon:
    for i in range(1, N-1):
        for j in range(1,N-1):
            Aw = (k*A)/(delta)
            Ae = (k*A)/(delta)
            An = (k*A)/(delta)
            As = (k*A)/(delta)
            Ap = Ae + Aw + An + As
            Tnew[i, j] = (Ae*T[i,j+1] + Aw*T[i,j-1] + An*T[i+1,j] + As*T[i-1,j])/Ap
    Tnew[0, :] = 1      # Top boundary
    
    errorMat = Tnew - T
    errorAbs = np.sum(np.abs(errorMat[:,:]))
    errorVector.append(errorAbs)
    T = Tnew.copy()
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
plt.show()


    
    
    
    