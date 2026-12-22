import numpy as np

def correction(y,X,b,r,M):
    n,t=y.shape
    E=y-X@b
    U,s,Vt=np.linalg.svd(E,full_matrices=False)
    F=Vt[:r].T; L=U[:,:r]*s[:r]
    P=F@F.T; Q=np.eye(t)-P; A=np.eye(n)-U[:,:r]@U[:,:r].T
    Li=np.linalg.pinv(L); e=E-L@F.T
    xs=X.transpose(2,0,1); Z=np.array([A@x@Q for x in xs]).reshape(len(b),-1)
    W=Z@Z.T/(n*t)
    mask=np.triu(np.ones((t,t)),1)-np.triu(np.ones((t,t)),M+1)
    B1=np.array([np.sum(P*mask*(e.T@x))/n for x in xs])
    B2=np.array([np.dot((e*e).sum(1),np.sum((A@x@F)*Li.T,axis=1))/t for x in xs])
    B3=np.array([np.dot((e*e).sum(0),np.sum((Q@x.T@Li.T)*F,axis=1))/n for x in xs])
    return b+np.linalg.solve(W,B1/t+B2/n+B3/t), (W,B1,B2,B3)
