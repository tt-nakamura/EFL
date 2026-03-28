import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL1D

t = np.linspace(-3, 4, 500)
# uniform acceleration
x = np.where(t<=0, 0,
             np.where(t<=1, np.sqrt(1+t**2) - 1,
                      (t+1)/np.sqrt(2) - 1))
v = np.where(t<=0, 0,
             np.where(t<=1, t/np.sqrt(1+t**2),
                      1/np.sqrt(2)))

a = np.where(t<=0, 0,
             np.where(t<=1, 1/np.sqrt(1+t**2)**3, 0))

r,E,_ = EFL1D(t,x,v,a)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 4)

plt.figure(figsize=(5,4.097))
plt.axes(aspect='equal')

for r,E in zip(r,E):
    plt.scatter(r[0], r[1], s=0.1, c=E, cmap='jet')

plt.axis((-5,5,-5,5))
plt.colorbar()
plt.tight_layout()
plt.savefig('fig1.png')
plt.show()
