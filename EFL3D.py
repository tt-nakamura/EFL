# references:
#   S. G. Arutunian, et al.
#     "Electric field lines of an arbitrarily moving charged particle"
#     American Journal of Physics 91 (2023) 913
#   D. Ruhlandt, S. Muhle and J. Eberlein
#     "Electric field lines of relativistically moving point charges"
#     American Journal of Physics 88 (2020) 5

import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import interp1d
from EFL2D import EFL2D

def EFL3D(t, r, v, a=None, da=None, d=None, n_only=False,
          boost_axis=None):
    """ Electric Field Lines from a point charge
        in three-dimensional motion
    t: 1d-array, shape(M)
    t = time coordinate (times c) in increasing order
        t[-1] is the time of EFL evalutation
    r,v,a,da: each 2d-array of same shape(3,M)
    r = space coordinates; r[i] = x,y,z for (i=0,1,2)
    v = velocity = dx/dt in unit of light velocity c,
        assume |v| != 0
    a = acceleration = dv/dt in unit of c^2,
        if a is None, a is computed from v by finite difference
        assume |a| != 0
    da = da/dt; this is required to compute torsion
        if da is None, da is computed from a by finite difference
    d: shape(N,2)
    d = initial EFL direction / radian
        d[:,j] = (elevation, azimuth) angles (j=0,1)
        if d is None, d is set as
        [[0,0],[0,pi],[0,pi/2],[0,-pi/2],[pi/2,0],[-pi/2,0]]
    boost_axis: int, 0 or 1 or 2
      d is set in the frame co-moving along boost_axis
      if boost_axis is None, d is set in rest frame of charge   
    return r,E,n: each shape(N,3,M)
    r = xyz coordinate of field lines
    E = electric field vector (for unit charge q=1)
    n = unit vector from the charge to observer
    r[:,j,:] = x,y,z coordinate (j=0,1,2)
    r[i,:,k] = i-th field line at k-th time
    if n_only is True, only n is returned, and r is not used.
    """
    if d is None:
        d = np.array([[0,0],[0,np.pi],[0,np.pi/2],[0,-np.pi/2],
                      [np.pi/2,0],[-np.pi/2,0]]) # shape(N,2)
    else:
        d = np.atleast_2d(d) # shape(N,3)

    beta = np.linalg.norm(v, axis=0) # shape(M)
    gamma = 1/np.sqrt(1 - beta**2) # shape(M)

    if a is None: a = np.gradient(v, t, axis=-1) # shape(3,M)

    a0 = np.all(np.equal(a,0), axis=1) # is acceleration zero?
    if np.any(a0):# const velocity
        j = np.argmax(a0); k=2-j
        vz = v[j,-1]; gz = 1/np.sqrt(1 - vz**2)
        v_,a_ = np.roll((v,a), k, axis=1)[:,:2] # shape(2,M)
        n = EFL2D(t/gz, None, v_*gz, a_*gz**2, d, n_only=True)
        n3 = n[:,2,None] # shape(N,1,M)
        # Lorentz boost
        n = np.hstack((n[:,:2]/gz, n3 + vz))/(1 + vz*n3)
        n = np.roll(n, -k, axis=1) # shape(N,3,M)
    else:
        lam,phi = d.T # shape(N,)
        n1,n3 = np.cos(lam), np.sin(lam) # shape(N,)
        n1,n2 = n1*np.cos(phi), n1*np.sin(phi) # shape(N,)

        if boost_axis is not None:
            j = boost_axis
            vz = v[j,-1]; gz = 1/np.sqrt(1 - vz**2)
            v_,a_ = np.roll((v,a), 2-j, axis=1)[:,:2,-1] # shape(2,)
            vp = np.hypot(*v_)
            v0 = np.hypot(vp,vz)
            ca,sa = vp/v0, vz/v0
            e1 = v_/vp; e2 = np.r_[-e1[1],e1[0]] # shape(2,)
            cd,sd = np.dot(a_,e2), sa*np.dot(a_,e1) # scalar
            rd = np.hypot(cd,sd)
            cd,sd = cd/rd, sd/rd
            ca,sa = ca*gz, sa*gz*np.sqrt(1 - v0**2)
            n3,n1 = n3*ca - n1*sa, n3*sa + n1*ca # shape(N,)
            n2,n3 = n2*cd - n3*sd, n2*sd + n3*cd # shape(N,)

        n0 = np.c_[n1,n2,n3] # shape(N,3)

        e1 = v/beta # shape(3,M)
        e2 = a - np.sum(a*e1, axis=0)*e1 # shape(3,M)
        e2 = e2/np.linalg.norm(e2, axis=0) # shape(3,M)
        e3 = np.cross(e1, e2, axis=0) # shape(3,M)

        if da is None: da = np.gradient(a, t, axis=-1) # shape(3,M)

        kappa = np.sum(a*e2, axis=0)/beta # shape(M)
        tau = np.sum(da*e3, axis=0)/kappa/beta # shape(M)
        gk = gamma*kappa # shape(M)

        gk  = interp1d(t, gk, kind='cubic', fill_value='extrapolate')
        tau = interp1d(t, tau, kind='cubic', fill_value='extrapolate')

        def difeq(y,t):
            a,b = gk(t), tau(t)
            return a*y[1], b*y[2] - a*y[0], -b*y[1]

        n = np.empty((len(n0), len(t), 3)) # shape(N,M,3)
        for i,y in enumerate(n0):
            n[i] = odeint(difeq, y, t[::-1])[::-1]

        n1,n2,n3 = np.rollaxis(n,-1)[:,:,None] # shape(N,1,M)

        # Lorentz transformation
        n1,n2,n3 = [n1 + beta,
                    n2/gamma,
                    n3/gamma]/(1 + beta*n1) # shape(N,1,M)

        n = n1*e1 + n2*e2 + n3*e3 # shape(N,3,M)

    if n_only: return n

    R = t[-1] - t # shape(M)
    r = r + R*n # shape(N,3,M)

    nv = np.sum(n*v, axis=1, keepdims=True) # shape(N,1,M)
    na = np.sum(n*a, axis=1, keepdims=True) # shape(N,1,M)
    eta = 1 - nv # shape(N,1,M)
    R[R==0] = np.nan # avoid division by zero
    E = ((1/gamma**2/R + na)*(n-v)/eta - a)/R/eta**2 # shape(N,3,M)

    return r,E,n

def EFLhelix(t, a, v, vz, d=None, n_only=False):
    """ Electric Field Lines of a point charge in helical motion
    t: 1d-array, shape(M)
    t = time coordinate (times c) in increasing order
        t[-1] is the time of EFL evalutation
    a,v,vz: each scalar
    a = radius of helix
    v = magnitude of velocity in unit of light velocity c
    vz = z-component of velocity / c
    d: shape(N,2)
    d = initial EFL direction / radian
        (in the frame co-moving along helical axis)
        d[:,j] = (elevation, azimuth) angles (j=0,1)
        if d is None, d is set as
        [[0,0],[0,pi],[0,pi/2],[0,-pi/2],[pi/2,0],[-pi/2,0]]
    return r0,r,E,n:
    r0: shape (3,M)
    r0[i,j] = i-th coordinate of charge at time j
    r,E,n: each shape(N,3,M)
    r = xyz coordinate of field lines
    E = electric field vector (for unit charge q=1)
    n = unit vector from the charge to observer
    r[:,j,:] = x,y,z coordinate (j=0,1,2)
    r[i,:,k] = i-th field line at k-th time
    if n_only is True, only n is returned.
    """
    vt = np.sqrt(v**2 - vz**2) # scalar
    omega = vt/a # scalar
    c,s = np.cos(omega*t), np.sin(omega*t) # shape(M)
    ca,sa = vt/v, vz/v # scalar
    e1 = np.stack((-s*ca, c*ca, np.full_like(t,sa))) # shape(3,M)
    e2 = np.stack((-c, -s, np.zeros_like(t))) # shape(3,M)
    e3 = np.stack((s*sa, -c*sa, np.full_like(t,ca))) # shape(3,M)
    gamma = 1/np.sqrt(1 - v**2) # scalar
    kappa,tau = omega*ca, omega*sa # scalar (curvature and torsion)
    gk = gamma*kappa # scalar
    sigma = np.hypot(gk, tau) # scalar
    R = t[-1] - t; sR = sigma*R # shape(M)

    if d is None:
        d = np.array([[0,0],[0,np.pi],[0,np.pi/2],[0,-np.pi/2],
                      [np.pi/2,0],[-np.pi/2,0]]) # shape(N,2)
    else:
        d = np.atleast_2d(d) # shape(N,2)

    lam,phi = d.T[:,:,None,None] # shape(N,1,1)
    n1,n3 = np.cos(lam), np.sin(lam) # shape(N,1,1)
    n1,n2 = n1*np.cos(phi+sR), n1*np.sin(phi+sR) # shape(N,1,M)

    ca,sa = gk/sigma, tau/sigma # scalar
    n3,n1 = n3*ca - n1*sa, n3*sa + n1*ca # shape(N,1,M)

    # Lorentz transformation
    n1,n2,n3 = [n1 + v,
                n2/gamma,
                n3/gamma]/(1 + v*n1) # shape(N,1,M)

    n = n1*e1 + n2*e2 + n3*e3 # shape(N,3,M)
    if n_only: return n

    r0 = np.stack((a*c, a*s, vz*t)) # shape(3,M) (helical motion)
    r = r0 + R*n # shape(N,3,M)

    # velocity and acceleration of the charge in helical motion
    v = np.stack((-vt*s, vt*c, np.full_like(t,vz))) # shape(3,M)
    a = -vt*omega*np.stack((c, s, np.zeros_like(t))) # shape(3,M)
    nv = np.sum(n*v, axis=1, keepdims=True) # shape(N,1,M)
    na = np.sum(n*a, axis=1, keepdims=True) # shape(N,1,M)
    eta = 1 - nv # shape(N,1,M)
    R[R==0] = np.nan # avoid division by zero
    E = ((1/gamma**2/R + na)*(n-v)/eta - a)/R/eta**2 # shape(N,3,M)

    return r0,r,E,n