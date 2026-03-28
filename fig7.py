import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL2D

# figure eight motion
r0 = 1 # maximum x coordinate
beta = [0.3,0.5,0.7,0.9] # maximum velocity / c
N = [24,24,18,10]
t = np.linspace(-25, 0, 1000)
phi = np.linspace(0, 2*np.pi, 100)
x0,y0 = r0*np.sin(phi), r0*np.sin(2*phi)/2

plt.figure(figsize=(5,5))

for i,beta in enumerate(beta):
    omega = beta/r0/np.sqrt(2)
    theta = omega*t

    c,s = np.cos(theta), np.sin(theta)
    c2,s2 = np.cos(2*theta), np.sin(2*theta)
    r = r0*np.stack((s, s2/2))
    v = r0*omega*np.stack((c, c2))
    a = -r0*omega**2*np.stack((s, 2*s2))

    r,_,_ = EFL2D(t,r,v,a, N=N[i])

    plt.subplot(2,2,i+1)
    plt.gca().set_aspect('equal')

    for r in r: plt.plot(r[0], r[1], 'r', lw=1)
    plt.plot(x0,y0,'k')

    plt.text(0,17,r'$\beta=%g$'%beta, fontsize=10,
             va='bottom', ha='center')

    plt.axis((-17,17,-17,17))
    if i<2: plt.tick_params(labelbottom=False)
    else:   plt.xticks((-10,0,10))
    if i%2: plt.tick_params(labelleft=False)
    else:   plt.yticks((-10,0,10))

plt.tight_layout()
plt.savefig('fig7.png')
plt.show()
