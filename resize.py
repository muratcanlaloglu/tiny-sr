import numpy as np
from scipy.sparse import csr_matrix
from functools import lru_cache

@lru_cache(None)
def matrix(n, scale):
    # Keys cubic with symmetric extension and antialiasing
    s=min(1,scale)
    p=(np.arange(int(n*scale))+.5)/scale-.5
    j=np.floor(p).astype(int)[:,None]+np.arange(1-int(2/s),1+int(2/s))
    t=abs(j-p[:,None])*s
    w=np.where(t<=1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2)
    j=np.minimum(j%(2*n),2*n-1-j%(2*n))
    return csr_matrix(((w/w.sum(1,keepdims=True)).ravel(),(np.repeat(np.arange(len(p)),j.shape[1]),j.ravel())),shape=(len(p),n))

def cubic(x,scale):
    for _ in range(2):
        h,w,*c=x.shape
        x=(matrix(h,scale)@x.reshape(h,-1)).reshape(-1,w,*c).swapaxes(0,1)
    return np.floor(x+.5).clip(0,255).astype('B')
