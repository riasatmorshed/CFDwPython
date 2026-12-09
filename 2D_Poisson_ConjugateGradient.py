# -*- coding: utf-8 -*-
"""
Created on Fri Jul 24 00:05:17 2026

@author: riasat
"""
import numpy as np

def myDomain(xL,yL,N):
    """
    xL = domain length
    yL = y domain length
    N = 100 # No of Grid Points == 99 subdivision
    """

    x = np.linspace(0,xL,N)
    y = np.linspace(0,yL,N)

    domain = np.zeros((N,N))

    def poissonBC(x, y):
        return (500*np.exp(-50*((1-x)**2 + y**2))+ 100*(1-y)*x)
    
    for i in range(N):
        for j in range(N):
            domain[i,j] = 0
            if j == 0 or j == N-1:
                domain[i,j] = poissonBC(x[j],y[i]) # Left Boundary Condtion and Right BC
            if i == N-1 or i == 0:
                domain[i,j] = poissonBC(x[j],y[i]) # Bottom Boundary Condition # Bottom BC and Top BC
    return domain,x,y

def sourceTerm(x, y):
    q = (1-x)**2 + y**2
    return 50000*(100*q - 2)*np.exp(-50*q)
# =========== Global Paramters =========== #
Lx = 1
Ly = 1
N = 100
dx = Lx/(N-1)
dy = Ly/(N-1)
tau =2*dx**2
tolerance = 1.0e-8
max_iterations = 100000
iteration = 0
res = np.inf
res_list = []
# =========== Solution =========== #
phi,x,y = myDomain(Lx,Ly,N)
Amat = np.zeros((N-2**2,N-2**2))
X, Y = np.meshgrid(x, y)
S = sourceTerm(X,Y)#sourceTerm(x[np.newaxis,:], y[:,np.newaxis]) #TODO
rhs = -S[1:-1,1:-1]
# =========== Creating the A matrix =========== #
Ap = 4/dx**2
Ae = -1/dx**2
Aw = -1/dx**2
An = -1/dx**2
As = -1/dx**2
for i in range(1,N-1): # 2 to 98
    for j in range(1,N-1):
        if i == 1:
            rhs[i,j] += phi[0,j]*(1/dx**2)
        if i == 98:
            rhs[i,j] += phi[99,j]*(1/dx**2)
        if j == 1:
            rhs[i,j] += phi[i,0]*(1/dx**2)
        if j == 98:
            rhs[i,j] += phi[i,99]*(1/dx**2)
        Amat[i,j] += Ap
        Amat[i+1,j] += An
        Amat[i-1,j] += As
        Amat[i,j+1] += Ae
        Amat[i,j-1] += Aw
# =========== CG Method Implementation =========== #  
rk = np.zeros((N-1,N-1))
rk = rhs-Amat*phi[1:-1,1:-1]
p_k = rk
p_k_old = p_k.copy()
while res > tolerance and iteration<max_iterations:
    rk_old = rk.copy()

    alpha_k = np.dot(rk.ravel(), rk.ravel())/(np.dot(p_k.T.ravel(), np.matmul(Amat, p_k).ravel())) #TODO: ravel()
    phi[1:-1,1:-1] = phi[1:-1,1:-1] + alpha_k*p_k
    rk = rhs-Amat*phi[1:-1,1:-1]
    beta_k_plus_1 = np.dot(rk.ravel(),rk.ravel())/np.dot(rk_old.ravel(),rk_old.ravel())
    p_k = rk + np.matmul(beta_k_plus_1,p_k_old)
    p_k_old = p_k.copy()
    # ========================================================
    # Poisson residual
    # ========================================================

    laplacian_phi = (
        (
            phi[1:-1, 0:-2]
            - 2.0*phi[1:-1, 1:-1]
            + phi[1:-1, 2:]
        ) / dx**2
        +
        (
            phi[0:-2, 1:-1]
            - 2.0*phi[1:-1, 1:-1]
            + phi[2:, 1:-1]
        ) / dy**2
    )

    rho = S[1:-1, 1:-1] - laplacian_phi
    
    # sqrt[(1/Nint) sum(rho_ij^2)]
    
    res = np.sqrt(np.mean(rho**2))
    res_list.append(res)
    iteration += 1