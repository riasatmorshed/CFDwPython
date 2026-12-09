# -*- coding: utf-8 -*-
"""
Created on Thu Jul  2 18:26:14 2026

@author: riasa
"""

#%% packages and constant
import numpy as np
dt = 0.001
tol = 1e-8
t0 = 0
tf = 4
L = 1
N = 500 # no of points
dx = L/(N-1)
maxIter = 10000
#%% vector defn
t = np.arange(t0,tf,dt)
x = np.linspace(0,L,N)
m = t.shape[0]
n = x.shape[0]
u = np.zeros((m,N)) #timestep x domain
u[0,:] = 1+0.2*np.sin(2*np.pi*x)
u[0,0] = 1
u[0,-1] = 1
x_old = []
#%% Main Solver
for i in range(m):
    if t[i] == 0:
        continue
    res = np.inf #residual
    u[i,:] = u[i-1,:]
    u[i,0] = 1
    u[i,-1] = 1
    iter = 0
    while res>tol:
        x_old = u[i,:].copy()
        for x_i in range(1,n-1):
            u[i,x_i] = (u[i-1,x_i]-dt/2*(u[i-1,x_i]*((u[i-1,x_i+1]-u[i-1,x_i-1])/(2*dx))))/(1+dt/2*((x_old[x_i+1]-u[i,x_i-1])/(2*dx)))
        temp4 = np.zeros(N-2)
        for x_i in range(1,n-1):
            temp1 = (u[i,x_i]-u[i-1,x_i])/dt
            temp2 = u[i-1,x_i] * (u[i-1,x_i+1]-u[i-1,x_i-1])/(2*dx)
            temp3 = u[i,x_i] * ((u[i,x_i+1]-u[i,x_i-1])/(2*dx))
            temp4[x_i-1] = temp1 + 1/2 * (temp2+temp3)
        res = np.sqrt(np.dot(temp4,temp4)/(N-2))
        iter += 1
        if iter>maxIter:
            print(f"Iteration has reached max limit for {t[i]:0.2f} s")
            break
    if res<tol:
        print(f"Iteration Converged for {t[i]:0.2f} s")
        print(f"This time {t[i]: 0.2f}s has taken {iter} no of iterations")
#%% Plotting
import matplotlib.pyplot as plt
plt.plot(x,u[-1,:], label = 'FinalTime')
plt.plot(x,u[0,:], label = 'Initial Time')
plt.legend()
plt.show()

