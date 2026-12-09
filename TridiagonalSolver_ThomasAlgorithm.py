# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 15:53:58 2026

@author: riasat
"""

import numpy as np

#identify a,b,c and d
def thomasAlg(Amat,d,lbc,rbc):
    """
    Amat = It takes a NxN matrix (including the boundaries)
    d = RHS vector which is of shape (1,N)
    lbc = left boundary condition
    rbc = right boundary condition
    """
    m,n = Amat.shape # m = row, n = column
    b = np.zeros((1,m))
    a = np.zeros((1,m))
    c = np.zeros((1,m-1))
    d = d.reshape(1,-1) # just make sure that the shape matches
    # ======= Extract the tridiagonal vectors ======= # 
    for i in range(1,m): # taking from the 2nd row
        for j in range(0,n):
            if i==j:
                b[0,i] = Amat[i,j]
            elif i==j+1:
                a[0,i] = Amat[i,j] #TODO
            elif i==j-1:
                c[0,i] = Amat[i,j]
    # ======= Forward Elimination ======= # 
    F = np.zeros((1,m))
    delta_i = np.zeros((1,m))    
    u = np.zeros((1,m)) # solution vector (including the boundaries)
    u[0,0] = lbc
    u[0,m-1] = rbc
    delta_i[0,0] = lbc
    for i in range(1,m-1): # you are going from 2nd one to second last one because range(m-1) does not include m-1
        F[0,i] = c[0,i]/(b[0,i]-a[0,i]*F[0,i-1])
        delta_i[0,i] = (d[0,i]-a[0,i]*delta_i[0,i-1])/(b[0,i]-a[0,i]*F[0,i-1])
    for i in range(m-2,0,-1): # up until 1! that's why it has 0 in the middle
        u[0,i] = delta_i[0,i]-F[0,i]*u[0,i+1]  
    return u