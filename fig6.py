import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL2D

# figure eight motion
r0 = 1 # maximum x coordinate
beta = 0.6 # maximum velocity / c
omega = beta/r0/np.sqrt(2)

t = np.linspace(-25, 0, 2000)
theta = omega*t

c,s = np.cos(theta), np.sin(theta)
c2,s2 = np.cos(2*theta), np.sin(2*theta)

r = r0*np.stack((s, s2/2))
v = r0*omega*np.stack((c, c2))
a = -r0*omega**2*np.stack((s, 2*s2))

r,E,_ = EFL2D(t,r,v,a,N=24)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 0.5)

plt.figure(figsize=(5,4.097))
plt.axes(aspect='equal')

for r,E in zip(r,E):
    plt.scatter(r[0], r[1], s=0.1, c=E, cmap='jet')

phi = np.linspace(0, 2*np.pi, 100)
plt.plot(r0*np.sin(phi), r0*np.sin(2*phi)/2, 'w')

plt.axis((-17,17,-17,17))
plt.colorbar()
plt.tight_layout()
plt.savefig('fig6.png')
plt.show()
