"""Fit on unrelated prompt states only. Export target-independent projected features for exact on-box head readout."""
import hashlib,json,struct
from pathlib import Path
import numpy as np

r=Path(__file__).parent
def load(role):
    raw=(r/'capture'/(role+'.bin')).read_bytes();offset=0;records={}
    while offset<len(raw):
        g,slot,depth,start,rows=struct.unpack_from('<5I',raw,offset);offset+=20
        assert depth in (2,4,8,32,40) and rows>0 and (g,slot,depth) not in records
        word=np.frombuffer(raw,dtype='<u2',count=rows*5120,offset=offset).copy().reshape(rows,5120);offset+=rows*10240
        records[g,slot,depth]=(start,word)
    assert offset==len(raw) and len(records)==10*4*5
    return records
def floats(w):
    return (w.astype(np.uint32)<<16).view(np.float32)
def bf16(x):
    a=np.ascontiguousarray(x,dtype=np.float32).view(np.uint32)
    return ((a+0x7fff+((a>>16)&1))>>16).astype('<u2')
def fit(x,y):
    mx=x.mean(0);my=y.mean(0);xx=x-mx;yy=y-my
    var=np.mean(xx*xx,axis=0);s=np.mean(xx*yy,axis=0)/(var+.01*var.mean())
    val,vec=np.linalg.eigh(xx@xx.T)
    eig=val[-32:];assert eig[0]>0
    v=xx.T @ (vec[:,-32:]/np.sqrt(eig))
    z=xx@v
    w=np.linalg.solve(z.T@z+np.eye(32,dtype=np.float32)*(.01*eig.mean()),z.T@(yy-xx*s))
    return mx,my,s,v,w
def export(role):
    data=load(role)
    def calibration(depth,groups=range(4)):
        rows=[]
        for g in groups:
            for j in range(4):
                start,x=data[g,j,depth];assert start==0
                rows.append(floats(x[2:]))
        return np.concatenate(rows)
    y=calibration(40);fits={};params={};holdout={}
    for depth in (2,4,8,32):
        x=calibration(depth);assert x.shape==y.shape
        fits[depth]=fit(x,y)
        xx=calibration(depth,range(3));yy=calibration(40,range(3))
        xo=calibration(depth,[3]);yo=calibration(40,[3])
        xm,ym,sc,vec,wt=fit(xx,yy)
        diag=ym+(xo-xm)*sc
        holdout[str(depth)]={name:float(np.mean((yo-pred)**2)/np.mean(yo**2)) for name,pred in
            [('raw',xo),('diagonal',diag),('rank32',diag+((xo-xm)@vec)@wt)]}
        for name,v in zip(('mean_x','mean_y','scale','basis','weight'),fits[depth],strict=True):params[f'd{depth}_{name}']=v
    np.savez(r/f'adapter-{role}.npz',**params)
    with (r/f'projection-{role}.bin').open('wb') as out:
        for g in range(4,10):
            for j in range(4):
                start,gold=data[g,j,40];rows=len(gold)
                variants=[gold]
                for depth in (2,4,8,32):
                    off,raw=data[g,j,depth];assert off==start and len(raw)==rows
                    mx,my,s,v,w=fits[depth];x=floats(raw)-mx
                    diag=my+x*s
                    variants.extend((raw,bf16(diag),bf16(diag+(x@v)@w)))
                for arm,words in enumerate(variants):
                    assert np.isfinite(floats(words)).all()
                    out.write(struct.pack('<4I',g-4,j,arm,rows));out.write(words.tobytes())
    return dict(calibration_rows=len(y),last_four_calibration_passages_relative_mse=holdout,depths=[2,4,8,32],rank=32,calibration_text_sha256=hashlib.sha256((r/'calibration.json').read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256((r/f'projection-{role}.bin').read_bytes()).hexdigest())
if __name__=='__main__':
    report={role:export(role) for role in ('head','worker')}
    (r/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
