# references:
#   D. Ruhlandt, S. Muhle and J. Eberlein
#     "Electric field lines of relativistically moving point charges"
#     American Journal of Physics 88 (2020) 5
#   S. G. Arutunian, et al.
#     "Electric field lines of an arbitrarily moving charged particle"
#     American Journal of Physics 91 (2023) 913

import numpy as np
from scipy.integrate import cumtrapz

def EFL2D(t, r, v, a=None, d=None, N=24, n_only=False):
    """ Electric Field Lines from a point charge
        in two-dimensional motion
    t: 1d-array, shape(M)
    t = time coordinate (times c) in increasing order
        t[-1] is the time of EFL evalutation
    r,v,a: each 2d-array of same shape(2,M)
    r = space coordinates; r[i] = x,y for (i=0,1)
    v = velocity = dx/dt in unit of light velocity c,
        assume |v| != 0
    a = acceleration = dv/dt in unit of c^2,
        if a is None, a is computed from v by finite difference
    d: shape(N,) or (N,2)
    d = initial EFL direction / radian
        if 1d-array, d = azimuthal angles in the plane of motion
        if 2d-array, d[:,j] = (elevation, azimuth) angles (j=0,1)
        if d is None, d = 2pi*N/i (i=0,1,...,N-1)
    N: scalar
    N = number of field lines emanating from the charge,
        used only if d is None
    return r,E,n: each shape(N,2,M) or (N,3,M)
    r = xyz coordinate of field lines
    E = electric field vector (for unit charge q=1)
    n = unit vector from the charge to observer
    r[:,j,:] = x,y,z coordinate (j=0,1,2)
    r[i,:,k] = i-th field line at k-th time
    if n_only is True, only n is returned, and r is not used.
    if d is None or 1d-array, r,E,n have shape(N,2,M)
    otherwise r,E,n have shape(N,3,M)
    """
    beta = np.linalg.norm(v, axis=0) # shape(M)
    gamma = 1/np.sqrt(1 - beta**2) # shape(M)
    e1 = v/beta  # shape(2,M)
    e2 = np.stack((-e1[1], e1[0])) # shape(2,M)

    if np.allclose(beta[1:], beta[:-1]): # const speed
        theta = np.unwrap(np.arctan2(v[1], v[0])) # shape(M)
        gt = gamma*(theta[-1] - theta)
    else:
        if a is None: a = np.gradient(v, t, axis=-1) # shape(2,M)
        kappa = np.sum(a*e2, axis=0)/beta # shape(M)
        gt = cumtrapz((gamma*kappa)[::-1],
                      t, initial=0)[::-1] # shape(M)
    if d is None:
        d = 2*np.pi/N*np.arange(N)[:,None] # shape(N,1)
    else:
        d = np.atleast_2d(d) # shape(N,1) or (N,2)

    if d.shape[1] == 2:
        lam,phi = d.T[:,:,None,None] # shape(N,1,1)
        n1,n3 = np.cos(lam), np.sin(lam) # shape(N,1,1)
        n1,n2 = n1*np.cos(phi+gt), n1*np.sin(phi+gt) # shape(N,1,M)
    else:
        phi = d[:,0,None,None] # shape(N,1,1)
        n1,n2 = np.cos(phi+gt), np.sin(phi+gt) # shape(N,1,M)

    # Lorentz transformation
    bn1 = 1 + beta*n1 # shape(N,1,M)
    n1 = (n1 + beta)/bn1 # shape(N,1,M)
    n2 = n2/gamma/bn1 # shape(N,1,M)

    n = n1*e1 + n2*e2 # shape(N,2,M)

    if d.shape[1] == 2:
        n = np.hstack((n, n3/gamma/bn1)) # shape(N,3,M)

    if n_only: return n # shape(N,2,M) or (N,3,M)

    if a is None: a = np.gradient(v, t, axis=-1) # shape(2,M)
    if d.shape[1] == 2:
        r,v,a = np.hstack(((r,v,a),
                           np.zeros((3,1,len(t))))) # shape(3,M)
    R = np.max(t) - t # shape(M)
    r = r + R*n # shape(N,2,M) or (N,3,M)

    nv = np.sum(n*v, axis=1, keepdims=True) # shape(N,1,M)
    na = np.sum(n*a, axis=1, keepdims=True) # shape(N,1,M)
    eta = 1 - nv # shape(N,1,M)
    R[R==0] = np.nan # avoid division by zero
    E = ((1/gamma**2/R + na)
         *(n-v)/eta - a)/R/eta**2 # shape(N,2,M) or (N,3,M)
    return r,E,n
