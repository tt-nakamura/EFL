import numpy as np
import matplotlib.pyplot as plt
from EFL import EFL3D

# oscillational helical motion
a = 1 # semimajor axis of elliptical motion
b = 5 # amplitude of oscillation
beta_t = 0.6 # maximum tangential velocity / c
beta_z = 0.6 # vertical velocity / c
t = np.linspace(-50, 0, 5000)
d = [[0,0],[0,np.pi],[0,np.pi/2],[0,-np.pi/2]]

mu,nu = beta_t/a, beta_z/b
cm,sm = np.cos(mu*t), np.sin(mu*t)
cn,sn = np.cos(nu*t), np.sin(nu*t)

r0 = np.stack((a*cm, a*sm, b*sn))
v0 = np.stack((-a*mu*sm, a*mu*cm, b*nu*cn))
a0 = np.vstack((-mu**2*r0[:2], -nu**2*r0[2]))
da = np.vstack((-mu**2*v0[:2], -nu**2*v0[2]))
r,E,_ = EFL3D(t,r0,v0,a0,da,d, boost_axis=2)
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
plt.savefig('fig10a.png')
plt.show()
#---------------------------------------------------------
t = np.linspace(-100, 0, 10000)
d = [[np.pi/2,0],[-np.pi/2,0],[np.pi/6,np.pi/2],[-np.pi/6,np.pi/2]]
cm,sm = np.cos(mu*t), np.sin(mu*t)
cn,sn = np.cos(nu*t), np.sin(nu*t)

r0 = np.stack((a*cm, a*sm, b*sn))
v0 = np.stack((-a*mu*sm, a*mu*cm, b*nu*cn))
a0 = np.vstack((-mu**2*r0[:2], -nu**2*r0[2]))
da = np.vstack((-mu**2*v0[:2], -nu**2*v0[2]))
r,E,_ = EFL3D(t,r0,v0,a0,da,d, boost_axis=2)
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
plt.savefig('fig10b.png')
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
plt.savefig('fig10c.png')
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
plt.savefig('fig10d.png')
plt.show()