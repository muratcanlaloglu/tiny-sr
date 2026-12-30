"""ByteSR Pro. Input and output are RGB uint8 arrays."""
from pathlib import Path
import numpy as np

def load():
    layers=[]
    with Path(__file__).with_name('pro.bin').open('rb') as f:
        for m,n in [(25,64),(64,64),(64,64),(64,16)]:
            scale=np.fromfile(f,'<f4',1)[0]
            weights=np.fromfile(f,'i1',(m+1)*n).reshape(m+1,n)*scale
            layers.append((weights[:-1],weights[-1]))
    return layers

def orient(a,k,reverse=False):
    if reverse and k&4:a=a.transpose(0,2,1)
    if k&1:a=a[:,::-1]
    if k&2:a=a[:,:,::-1]
    if not reverse and k&4:a=a.transpose(0,2,1)
    return a

def predict(a,layers,views):
    center=a[:,2,2,None,None]
    scale=np.sqrt(a[:,1:4,1:4].var((1,2),keepdims=True)+16)
    z=((a-center)/scale).clip(-4,4)
    out=np.zeros((len(a),4,4),'f')
    for k in range(views):
        x=orient(z,k).reshape(-1,25)
        for i,(w,b) in enumerate(layers):
            x=x@w+b
            if i<3:x=np.maximum(x,.1*x)
        out+=orient(x.reshape(-1,4,4),k,True)
    return center+out*(scale/views)

def raw(rgb,views=8):
    if views not in (1,4,8):raise ValueError('Use 1, 4 or 8 views')
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected H x W x 3 uint8')
    h,w,_=rgb.shape
    result=np.empty((4*h,4*w,3),'B')
    layers=load()
    padded=np.pad(rgb.astype('f'),((2,2),(2,2),(0,0)),'symmetric')
    patches=np.lib.stride_tricks.sliding_window_view(padded,(5,5),(0,1))
    rows=max(1,8000//(3*w))
    for i in range(0,h,rows):
        a=patches[i:i+rows].reshape(-1,5,5)
        pred=predict(a,layers,views).reshape(-1,w,3,4,4)
        block=pred.transpose(0,3,1,4,2).reshape(-1,w*4,3)
        result[4*i:4*(i+rows)]=np.rint(block).clip(0,255)
    return result

def sr(rgb,views=8):
    from resize import cubic
    z=raw(rgb,views)
    residual=rgb.astype('f')-cubic(z,.25)
    delta=cubic((residual+128).clip(0,255),4).astype('f')-128
    return np.rint(z+1.25*delta).clip(0,255).astype('B')
