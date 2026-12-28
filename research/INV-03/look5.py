# how fast the rests are forgotten: |C J_k B| on real sequences, with the best size for each direction
import json,sys,numpy as np,tube as T
from multiprocessing import Pool
def look(r0):
    net=T.full(tuple(np.array(q) if isinstance(q,list) else q for q in r0['net'])); law,w=T.program(net)
    law=None if law is None else law
    d=0 if law is None else len(law[0])-1; t=T.Tube(net,law,2,2,runs=60000); sh=np.array([8]*d+[8,8]) if d<3 else np.array([4]*d+[8,8]); t.even(sh); *_,rest,_,_,_=t.fit(sh); U,s,_=np.linalg.svd(rest.T@rest); m=len(net[7]); B=U; C=B.T
    rng=np.random.default_rng(0); n=3000; h=t.h[rng.integers(0,len(t.h),n)]; J=np.tile(np.eye(m),(n,1,1)); out=[]
    for k in range(1,9):
        x=T.pasts((n,1),rng)[:,0]; eps=1e-6; h2=T.play1(net,h,x); D=np.stack([(T.play1(net,h+eps*np.eye(m)[i],x)-h2)/eps for i in range(m)],2); J=D@J; h=h2
        M=abs(np.einsum('ab,nbc,cd->nad',C,J,B)); r=np.sqrt(np.maximum(s,1e-12)); r/=r.max(); r=r+1e-3; best=9e9
        for _ in range(60):
            g=(M@r).max(0); best=min(best,(g/r).max()); r=np.maximum(g/g.max(),1e-4)*.5+r*.5
        out.append(best)
    return f"{r0['kind']:5s} {r0['seed']} "+" ".join(f"{q:6.2f}" for q in out)+" | "+str(w)[:90]
if __name__=="__main__":
    rows=[q for f in sys.argv[1:] for q in json.load(open(f'results/{f}.json'))]
    with Pool(16) as P:
        for l in P.imap(look,rows): print(l,flush=True)
