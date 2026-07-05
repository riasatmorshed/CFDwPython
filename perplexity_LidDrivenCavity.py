# -*- coding: utf-8 -*-
"""
Created on Sat Aug 23 03:47:22 2025

@author: riasa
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
Re = 100 #Reynolds Number 
delta = 4.5 #Artificial Compressibility

# define the collocated grid
u_final = np.zeros((N,N))
v_final = np.zeros((N,N))
p_final = np.zeros((N,N))
u_final[0,:] = 1

# define the staggered grid
u_stagger = np.zeros((N+1,N))
v_stagger = np.zeros((N,N+1))
p_stagger = np.ones((N+1,N+1)) 

u_staggerN = np.zeros((N+1,N))
v_staggerN = np.zeros((N,N+1))
p_staggerN = np.zeros((N+1,N+1)) 

# define the BC on staggered grid
u_stagger[0,:] = 2  # ← moved from u_staggerN to u_stagger (initial condition)

# define the vectors
#errorMat = np.zeros((N,N))
errorAbs = 1
errorVector = []
time = []

# Solve for x- momentum equation
while errorAbs > epsilon:
    # Calculation for Interior Points
    for i in range(1, N-1):
        for j in range(1,N-1):
            pressure_x = -(p_stagger[i,j+1]-p_stagger[i,j])/h
            conv1_x = ((0.5*(u_stagger[i,j+1]+u_stagger[i,j]))**2 -
                       (0.5*(u_stagger[i,j-1]+u_stagger[i,j]))**2)/h      
            
            conv2_x = (((0.5*(u_stagger[i-1,j]+u_stagger[i,j]))*(0.5*(v_stagger[i-1,j]+v_stagger[i-1,j+1]))) -
                       ((0.5*(u_stagger[i,j]+u_stagger[i+1,j]))*(0.5*(v_stagger[i,j]+v_stagger[i,j+1]))))/h  
            
            diffusion_x = (1/Re)*((u_stagger[i,j+1]-2*u_stagger[i,j]+u_stagger[i,j-1])/h**2 + 
                                  ((u_stagger[i+1,j]-2*u_stagger[i,j]+u_stagger[i-1,j])/h**2))
            u_staggerN[i,j] = u_stagger[i,j] + dt*(pressure_x+diffusion_x-conv1_x-conv2_x)
            
    # Calculation for Boundary Points
    u_staggerN[0,:] = 2-u_staggerN[1,:] # Top Boundary Condition
    u_staggerN[N,:] = -u_staggerN[N-1,:] # Bottom Boundary Condition
    u_staggerN[1:N-1,0] = 0 # Left Boundary Condition
    u_staggerN[1:N-1,N-1] = 0 # Right Boundary Condition
    
# Solve for y- momentum equation

    # Calculation for Interior Points
    for i in range(1, N-1):
        for j in range(1,N-1):
            pressure_y = -(p_stagger[i,j]-p_stagger[i+1,j])/h
            conv1_y = ((0.5*(v_stagger[i,j]+v_stagger[i-1,j]))**2 -
                       (0.5*(v_stagger[i,j]+v_stagger[i+1,j]))**2)/h      
            
            conv2_y = (((0.5*(u_stagger[i,j]+u_stagger[i+1,j]))*(0.5*(v_stagger[i,j]+v_stagger[i,j+1]))) -
                       ((0.5*(u_stagger[i,j-1]+u_stagger[i+1,j-1]))*(0.5*(v_stagger[i,j]+v_stagger[i,j-1]))))/h  
            
            diffusion_y = (1/Re)*((v_stagger[i,j+1]-2*v_stagger[i,j]+v_stagger[i,j-1])/h**2 + 
                                  ((v_stagger[i+1,j]-2*v_stagger[i,j]+v_stagger[i-1,j])/h**2))
            v_staggerN[i,j] = v_stagger[i,j] + dt*(pressure_y+diffusion_y-conv1_y-conv2_y)
            
    # Calculation for Boundary Points
    v_staggerN[0,1:N-1] = 0 # Top Boundary Condition
    v_staggerN[N-1,1:N-1] = 0 # Bottom Boundary Condition
    v_staggerN[:,0] = -v_staggerN[:,1] # Left Boundary Condition
    v_staggerN[:,N] = -v_staggerN[:,N-1] # Right Boundary Condition  # ← fixed index (N instead of N+1)
    
    # Continuity Equation
    for i in range(1, N-1):
        for j in range(1,N-1):
            p_staggerN[i,j] = p_stagger[i,j]-delta*dt*(u_stagger[i,j]-u_stagger[i,j-1]+  # ← using old u/v for p update (stability)
                                                       v_stagger[i-1,j]-v_stagger[i,j])/h
    # Calculation for Boundary Points
    p_staggerN[0,:] =p_staggerN[1,:]
    p_staggerN[N,:] = p_staggerN[N-1,:]  # ← fixed index (N instead of N+1)
    p_staggerN[:,0] = p_staggerN[:,1]
    p_staggerN[:,N] = p_staggerN[:,N-1]  # ← fixed index (N instead of N+1)
    
    # Continuity Residual for Monitoring Error
    errorAbs = 0
    for i in range(1, N-1):  # ← matched ranges to interior for consistency
        for j in range(1,N-1):
            errorAbs = errorAbs + abs(((u_staggerN[i,j]-u_staggerN[i,j-1])+
                                (v_staggerN[i-1,j]-v_staggerN[i,j]))/h)
    #errorMat = (u_staggerN-u_stagger+v_staggerN-v_stagger)
    #errorAbs = np.sum(np.abs(errorMat[:,:]))
    errorVector.append(errorAbs)
    if counter%100 == 0:
        print(f'We are at iteration level: {counter} and Error is at: {errorAbs: .4e}' )
    # Assigning Values for continuing iteration
    u_stagger = u_staggerN.copy()
    v_stagger = v_staggerN.copy()
    p_stagger = p_staggerN.copy()
    time.append(counter*dt)
    counter = counter + 1
