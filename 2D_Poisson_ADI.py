# -*- coding: utf-8 -*-
"""
Created on Tue Jul 21 00:42:21 2026

@author: riasat
"""
import numpy as np

def myDomain(xL,yL,N):
    """
    xL = domain length
    yL = y domain length
    N = 100 # No of Grid Points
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

def thomasAlg(a,b,c,d,lbc,rbc,N):
    """
    d = RHS vector which is of shape (1,N-1)
    lbc = left boundary condition
    rbc = right boundary condition
    N = total grid points
    """

    # ======= Forward Elimination ======= # 
    F = np.zeros((1,N))
    delta_i = np.zeros((1,N))    
    u = np.zeros((1,N)) # solution vector (including the boundaries)
    u[0,0] = lbc
    u[0,N-1] = rbc
    delta_i[0,0] = lbc
    for i in range(1,N-1): # you are going from 2nd one to second last one because range(m-1) does not include m-1
        F[0,i] = c[0,i]/(b[0,i]-a[0,i]*F[0,i-1])
        delta_i[0,i] = (d[0,i]-a[0,i]*delta_i[0,i-1])/(b[0,i]-a[0,i]*F[0,i-1])
    for i in range(N-2,0,-1): # up until 1! that's why it has 0 in the middle
        u[0,i] = delta_i[0,i]-F[0,i]*u[0,i+1]  
    return u

# =========== Global Paramters =========== #
Lx = 1
Ly = 1
N = 100
dx = Lx/(N-1)
dy = Ly/(N-1)
tau =2*dx**2
tolerance = 1.0e-8
max_iterations = 100000
d_ij = np.zeros((1,N))
res_list = []
# =========== Solution =========== #
phi,x,y = myDomain(Lx,Ly,N)
m,n = phi.shape
rx = tau/(2*dx**2)
ry = tau/(2*dy**2)
X, Y = np.meshgrid(x, y)
S = sourceTerm(X,Y)#sourceTerm(x[np.newaxis,:], y[:,np.newaxis]) #TODO
lower_a = -rx*np.ones((1,N))
lower_a[0,1] = 0
upper_c = -rx*np.ones((1,N))
upper_c[0,N-2] = 0
diag_b = (1+2*rx)*np.ones((1,N))
# ================================ ADI =========================== #
res = np.inf
iteration = 0
while res > tolerance and iteration < max_iterations:
    # =========== First Half: x sweep(computationally in j direction)- going from top to bottom =========== #

    
    for i in range(1,N-1): # N-1 is the boundary points so for interior only it is  N-2
        lbc = phi[i,0]
        rbc = phi[i,N-1]
        d_ij[0,1:-1] = phi[i,1:-1]+ry*(phi[i-1,1:-1]-2*phi[i,1:-1]+phi[i+1,1:-1])-tau/2*sourceTerm(x[1:-1], y[i])
        d_ij[0,1] = d_ij[0,1] + rx*lbc
        d_ij[0,N-2] = d_ij[0,N-2] + rx*rbc
        phi[i,:] = thomasAlg(lower_a, diag_b, upper_c, d_ij, lbc, rbc, N)
    phi_star = phi.copy()
    # =========== Second Half: y sweep(computationally in i direction)- going from left to right =========== #
    for j in range(1,N-1):
        lbc = phi[0,j]
        rbc = phi[N-1,j]
        d_ij[0,1:-1] = phi_star[1:-1,j]+ry*(phi_star[1:-1,j-1]-2*phi_star[1:-1,j]+phi_star[1:-1,j+1])-tau/2*sourceTerm(x[j], y[1:-1])
        d_ij[0,1] = d_ij[0,1]+ry*lbc
        d_ij[0,N-2] = d_ij[0,N-2]+ry*rbc
        phi[:,j] = thomasAlg(lower_a, diag_b, upper_c, d_ij, lbc, rbc, N)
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

    if iteration % 100 == 0 or res <= tolerance:
        print(
            f"Iteration = {iteration:6d}, "
            f"Residual = {res:.12e}"
        )


if res <= tolerance:
    print(
        f"\nConverged after {iteration} iterations. "
        f"Final residual = {res:.12e}"
    )
else:
    print(
        f"\nMaximum iteration count reached. "
        f"Final residual = {res:.12e}"
    )
#%%
import matplotlib.pyplot as plt

X, Y = np.meshgrid(x, y)
plt.contourf(X, Y, phi, 256, cmap='jet')
plt.colorbar(label='phi')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Poisson solution')
plt.show()