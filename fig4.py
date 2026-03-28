import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL2D

# syncrotron radiation
r0 = 1 # radius of circular motion
beta = 0.6 # velocity / c
omega = beta/r0

t = np.linspace(-25, 0, 2000)
theta = omega*t

r = r0*np.stack((np.cos(theta), np.sin(theta)))
v = beta*np.stack((-np.sin(theta), np.cos(theta)))
a = -omega**2*r

r,E,_ = EFL2D(t,r,v,a,N=18)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 0.5)

plt.figure(figsize=(5,4.097))
plt.axes(aspect='equal')

for r,E in zip(r,E):
    plt.scatter(r[0], r[1], s=0.1, c=E, cmap='jet')

phi = np.linspace(0, 2*np.pi, 100)
plt.plot(r0*np.cos(phi), r0*np.sin(phi), 'k')

plt.axis((-17,17,-17,17))
plt.colorbar()
plt.tight_layout()
plt.savefig('fig4.png')
plt.show()
