# references:
#   D. Ruhlandt, S. Muhle and J. Eberlein
#     "Electric field lines of relativistically moving point charges"
#     American Journal of Physics 88 (2020) 5
#   R. Y. Tsien, "Pictures of Dynamic Electric Fields"
#     American Journal of Physics 40 (1972) 46

import numpy as np

def EFL1D(t, x, v, a=None, d=None, N=24, n_only=False):
    """ Electric Field Lines from a point charge
        in one-dimensional motion
    t,x,v,a: each 1d-array of same shape(M)
    t = time coordinate (times c) in increasing order
        t[-1] is the time of EFL evalutation
    x = space coordinate in one dimension
    v = velocity = dx/dt in unit of light velocity c,
    a = acceleration = dv/dt in unit of c^2,
        used only if nE is True,
        if a is None, a is computed from v by finite difference
    d: shape(N,)
    d = azimuthal angle of initial EFL direction / radian
        if d is None, d = 2pi*j/N (j=0,1,...,N-1)
    N: scalar
    N = number of field lines emanating from the charge,
        used only if d is None
    return r,E,n: each shape(N,2,M)
    r = xy coordinate of field lines
    E = electric field vector (for unit charge q=1)
    n = unit vector from the charge to observer
    r[:,j,:] = x,y coordinate (j=0,1)
    r[i,:,k] = i-th field line at k-th time
    if n_only is True, only n is returned,
                       and t,x,a are not used.
    """
    gamma = 1/np.sqrt(1 - v**2) # shape(M)

    if d is None:
        d = 2*np.pi/N*np.arange(N)[:,None,None]
    else:
        d = np.atleast_3d(d) # shape(N,1,1)

    n1,n2 = np.cos(d), np.sin(d) # shape(N,1,1)
    # Lorentz transformation
    n1,n2 = [n1 + v, n2/gamma]/(1 + v*n1) # shape(N,1,M)
    n = np.hstack((n1,n2)) # shape(N,2,M)

    if n_only: return n

    R = np.max(t) - t # shape(M,)
    r = np.hstack((x + R*n1, R*n2)) # shape(N,2,M)

    if a is None: a = np.gradient(v,t) # shape(M)
    n1v = np.hstack((n1-v, n2)) # shape(N,2,M)
    eta = 1 - n1*v # shape(N,1,M)
    R[R==0] = np.nan # avoid division by zero
    E = ((1/gamma**2/R + n1*a)*n1v/eta - a)/R/eta**2 # shape(N,2,M)

    return r,E,n