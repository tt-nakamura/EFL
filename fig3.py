import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL1D

# oscillating charge
x0 = 1 # amplitude of oscillation
beta = 0.8 # maximum velocity / c
omega = beta/x0 # angular frequency

t = np.linspace(-30, 0, 1500)
x = x0*np.sin(omega*t)
v = beta*np.cos(omega*t)
a = -omega**2*x

r,E,_ = EFL1D(t,x,v,a,N=18)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 2)

plt.figure(figsize=(5,4.097))
plt.axes(aspect='equal')

for r,E in zip(r,E):
    plt.scatter(r[0], r[1], s=0.5, c=E, cmap='jet')

plt.axis((-19.9,19.9,-19.9,19.9))
plt.colorbar()
plt.tight_layout()
plt.savefig('fig3.png')
plt.show()
