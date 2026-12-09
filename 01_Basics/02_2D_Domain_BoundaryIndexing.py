# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 03:09:40 2025

    This is my test code where I tried to create a 2D domain with left, right, top and bottom boundary
    being 1. Inspect the "domain" variable if needed

Issue:
    1. Remember I just defined total no of grid points as "N". So, they will be numbered by Python as
    0,1,....(N-1).
    That is why my conditionals was like "i == N-1"
    2. "i" represents the rows in the computational domain and "j" represents the columns in computational
    domain
    3. But be aware of the direction, i == N -1 is your bottom boundary
    and i == 0 being your top boundary. so "i" dictates north/south and "j" dictates east/west.
    This is particularly helpful for programming the CFD algorithm
    
@author: riasa
"""

import numpy as np

x = 1 # x domain length
y = 1 # y domain length
N = 100 # No of Grid Points

#dx = x/N
#dy = y/N

#Lx = np.linspace(0,x,N)
#Lx = np.linspace(0,y,N)

domain = np.zeros((N,N))

for i in range(N):
    for j in range(N):
        domain[i,j] = 0
        if j == 0 or j == N-1:
            domain[i,j] = 1 # Left Boundary Condtion and Right BC
        if i == N-1 or i == 0:
            domain[i,j] = 1 # Bottom Boundary Condition # Bottom BC and Top BC
            
