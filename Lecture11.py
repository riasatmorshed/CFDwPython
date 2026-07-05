# -*- coding: utf-8 -*-
"""
Created on Thu Jul 31 02:46:48 2025

This is from Tanmay's video. This part is even better. Because unlike my code, here, the domain is
vectorized'
And the boundary condition is: only the top boundary has a temperature of 1

@author: riasa
"""

import numpy as np

N = 100

grid = np.zeros((N,N))

grid[0,:] = 1
