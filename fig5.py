import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL2D

# syncrotron radiation
r0 = 1 # radius of circular motion
beta = [0.3,0.5,0.7,0.9] # velocity / c
N = [24,18,10,4]
t = np.linspace(-25, 0, 1000)
phi = np.linspace(0, 2*np.pi, 100)
x0,y0 = r0*np.cos(phi), r0*np.sin(phi)

plt.figure(figsize=(5,5))

for i,beta in enumerate(beta):
    omega = beta/r0
    theta = omega*t

    r = r0*np.stack((np.cos(theta), np.sin(theta)))
    v = beta*np.stack((-np.sin(theta), np.cos(theta)))

    r,_,_ = EFL2D(t,r,v, N=N[i])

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
plt.savefig('fig5.png')
plt.show()
