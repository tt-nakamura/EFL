import numpy as np
import matplotlib.pyplot as plt
from EFL import EFLhelix

# helical motion
a = 1 # radius of circular motion
v = 0.8 # velocity / c
vz = 0.6 # vertical velocity / c
t = np.linspace(-50, 0, 5000)

d = [[0,0],[0,np.pi],[0,np.pi/2],[0,-np.pi/2]]
r0,r,E,_ = EFLhelix(t,a,v,vz,d)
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
plt.savefig('fig8a.png')
plt.show()
#---------------------------------------------------------
t = np.linspace(-100, 0, 10000)
n0 = [[np.pi/2,0],[-np.pi/2,0],[np.pi/6, np.pi/2],[-np.pi/6, np.pi/2]]
r0,r,E,_ = EFLhelix(t,a,v,vz,n0)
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
plt.savefig('fig8b.png')
plt.show()
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
for j in range(2,3):
    ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig8c.png')
plt.show()
#---------------------------------------------------------
fig = plt.figure(figsize=(5,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot(r0[0],r0[1],r0[2],'k')
for j in range(3,4):
    ax.scatter(r[j,0],r[j,1],r[j,2],s=0.1,c=E[j],cmap='jet')

ax.set_box_aspect((np.diff(ax.get_xlim())[0],
                   np.diff(ax.get_ylim())[0],
                   np.diff(ax.get_zlim())[0]))
plt.tight_layout()
plt.savefig('fig8d.png')
plt.show()