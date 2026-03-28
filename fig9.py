import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL3D

# elliptical helical motion
a = 1 # semimajor axis of elliptical motion
e = 0.5 # (semiminor axis)/(semimajor axis)
beta_t = 0.6 # maximum tangential velocity / c
beta_z = 0.6 # vertical velocity / c
t = np.linspace(-50, 0, 5000)
d = [[0,0],[0,np.pi],[0,np.pi/2],[0,-np.pi/2]]

omega = beta_t/a
theta = omega*t
c,s = np.cos(theta), np.sin(theta)

r0 = np.stack((a*c, a*e*s, beta_z*t))
v0 = np.stack((-beta_t*s, beta_t*e*c, np.full_like(t, beta_z)))
a0 = -a*omega**2*np.stack((c, e*s, np.zeros_like(t)))
r,E,_ = EFL3D(t,r0,v0,a0, d=d)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 1)
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
for j in range(len(d)):
    ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig9a.png')
plt.show()
#---------------------------------------------------------
t = np.linspace(-100, 0, 10000)
d = [[np.pi/2,0],[-np.pi/2,0],[np.pi/6,np.pi/2],[-np.pi/6,np.pi/2]]
theta = omega*t
c,s = np.cos(theta), np.sin(theta)

r0 = np.stack((a*c, a*e*s, beta_z*t))
v0 = np.stack((-beta_t*s, beta_t*e*c, np.full_like(t, beta_z)))
a0 = -a*omega**2*np.stack((c, e*s, np.zeros_like(t)))
r,E,_ = EFL3D(t,r0,v0,a0, d=d)
E = np.linalg.norm(E, axis=1)
E = np.clip(np.log(E), None, 0.1)
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
for j in range(2):
    ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig9b.png')
plt.show()
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
j = 2
ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig9c.png')
plt.show()
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
j = 3
ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig9d.png')
plt.show()