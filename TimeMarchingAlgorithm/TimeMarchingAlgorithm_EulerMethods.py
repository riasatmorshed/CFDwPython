# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 13:30:07 2026

@author: riasat
Source: https://youtu.be/ITFolyl_66U?si=U9Z_B5BNcxO3xytz
Key Takeaways:
    1. Numpy doesn't have any ODE integrator. Scipy has that
    2. SciPy expects lambda function in lambda x,t- way. My SymPy github has it the other way! IDK what changed 
    3. For inverse matrix, you need np.linalg.inv()- not np.inv()
    4. Even though backward Euler is an implicit method, since this is linear system, or an ODE (ODE is linear
   and PDE is non-linear), we can use an ODE (any linear system, for that matter)to convert an implicit 
    time-marching method into an explicit one. Same goes for using Runge-Kutta
    4. Defining a 2D matrix in numpy is still tricky. Look at line 29
"""
#%% Import Packages
import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
#%% constant defn
w = 2*np.pi #natural frequency
zeta = 0.25 #damping ratio
dt = 0.01 #time-step
T = 10 #total time

#%% vector defn
t = np.arange(0,T,dt) #time-vector
x0 = np.array([[2],[0]]) #2x1: first row: position, second row: velocity
A = np.array([[0, 1],[-w**2, -2*zeta*w]]) #2x2
m = A.shape[0]
n = t.shape[0]
x_fwd = np.zeros((m,n))
x_bkd = np.zeros((m,n))
x_fwd[:,0] = x0[:,0]
x_bkd[:,0] = x0[:,0]
#%% solution: Forward Euler (x_fwd) and Backward Euler (x_bkd)

for i in range(1,n):
    x_fwd[:,i] = (np.eye(m)+dt*A)@x_fwd[:,i-1]
    x_bkd[:,i] = np.linalg.inv((np.eye(m)-dt*A))@x_bkd[:,i-1]

#%% Default Solver: SciPy's numerical integrator
ss_model = lambda x,t: A@x
x_odeint = sc.integrate.odeint(ss_model,x0.flatten(),t)    
#%% Plotting
plt.figure()
plt.title('Position')
plt.plot(t,x_fwd[0,:],'-',color = 'blue',label = 'Forward Euler')
plt.plot(t,x_bkd[0,:],'-.',linewidth = 3, color = 'red',label = 'Backward Euler')
plt.plot(t,x_odeint.T[0,:],':',linewidth = 3, color = 'black',label = 'Default Integrator')
plt.xlabel("Time")
plt.ylabel("Response")
plt.legend()
plt.grid(True)
plt.show()
plt.figure()
plt.title('Velocity')
plt.plot(t,x_fwd[1,:],'-',color = 'blue',label = 'Forward Euler')
plt.plot(t,x_bkd[1,:],'-.',linewidth = 3, color = 'red',label = 'Backward Euler')
plt.plot(t,x_odeint.T[1,:],':',linewidth = 3, color = 'black',label = 'Default Integrator')
plt.xlabel("Time")
plt.ylabel("Response")
plt.legend()
plt.grid(True)
plt.show()