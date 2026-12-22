"""Lu-Su-style adaptive factor shrinkage benchmark (implementation-specific; partial: no regressor
selection, no final Lu-Su correction). select() is copied verbatim from simulation/main/dgp3_pilot.py
(the code behind the paper's agLasso results); it is generic in the number of regressors."""
import numpy as np
from scipy.optimize import minimize

def select(y,x,b):
 n,t=y.shape; e=y-x@b; _,s,v=np.linalg.svd(e,full_matrices=False); d=s[:8]**2/(n*t); q=v[:8].T
 # orthonormal temporal basis, group coefficient A=L*sqrt(T)*d
 Y=y@q; X=np.einsum('ntk,tr->nrk',x,q); yo=y-Y@q.T; xo=x-np.einsum('nrk,tr->ntk',X,q)
 H=np.einsum('ntk,ntl->kl',xo,xo); h=np.einsum('ntk,nt->k',xo,yo)
 gam=np.geomspace(.01,25,50)*y.var()*d[0]**4/np.sqrt(n*t)/np.log(n*t)
 # profile objective and exact gradient; threshold for A = gamma*N*T/(2 sqrt(N)*sqrt(T)*d^5)
 B=b.copy(); best=None; maxgrad=0
 for g in gam:
  th=g*np.sqrt(n*t)/(2*d**5)
  def obj(B):
   E=Y-X@B; norm=np.linalg.norm(E,axis=0); a=np.maximum(0,1-th/np.maximum(norm,1e-300)); R=E*(1-a); eo=yo-xo@B
   val=(np.sum(eo**2)+np.sum(R**2)+2*np.dot(th,norm*a))/(n*t)
   grad=-2*(h-H@B+np.einsum('nrk,nr->k',X,R))/(n*t)
   return val,grad
  z=minimize(obj,B,jac=True,method='BFGS',options={'gtol':1e-9}); B=z.x; maxgrad=max(maxgrad,np.linalg.norm(z.jac)); E=Y-X@B; norm=np.linalg.norm(E,axis=0); active=norm>th; rss=(np.sum((yo-xo@B)**2)+np.sum(np.minimum(norm,th)**2))/(n*t); ic=rss+y.var()*np.log(np.sqrt(min(n,t)))/min(n,t)*active.sum()
  if best is None or ic<best[0]: best=(ic,active.sum(),*B)
 return best,maxgrad

