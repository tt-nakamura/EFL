import numpy as np
from EFL1D import EFL1D
from EFL2D import EFL2D
from EFL3D import EFL3D,EFLhelix

def EFL(t, r, v=None, a=None, *arg, **kwarg):
    """ Electric Field Lines from a point charge
    if r is 1d-array, EFL1D is called.
    if r is 2d-array and have shape(2,M), EFL2D is called.
    if r is 2d-array and have shape(3,M), EFL3D is called.
    see EFL1D, EFL2D, EFL3D for more documents
    """
    if v is None: v = np.gradient(v, t, axis=-1)
    r = np.asarray(r)
    if r.ndim == 1: return EFL1D(t,r,v,a,*arg,**kwarg)
    if r.shape[0]==2: return EFL2D(t,r,v,a,*arg,**kwarg)
    if r.shape[0]==3: return EFL3D(t,r,v,a,*arg,**kwarg)
    raise RuntimeError("r wrong shape")
