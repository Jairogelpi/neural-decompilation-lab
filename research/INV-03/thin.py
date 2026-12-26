"""What a proof costs: three looks on the laptop, not an evaluation (SHARP.md, section 18). Each prints one line for each case; they are kept in results/thin.json.

python thin.py halved 202            how many more cells are reached if they are half as large
python thin.py boxes 202 right 1 64  the search with one box of rests for each cell of z
python thin.py wide average          rests and growth in networks with 16 numbers of memory"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(p) for p in HERE.parent.glob("INV*")]
RESULTS = HERE / "results"


def halved():
    import reach as R
    Z, V = R.Z, R.V
    net={x[1]["seed"]:x for x in R.B.nets()}[int(sys.argv[1])]
    case=Z.Case(V.net(net[1]),Z.program(net),V.key(net[1],977)); cells=R.A.Carve(case,case.cells,64,1.)
    for parts,nr in ((1,64),(2,128)):
        c,o=R.reach(case,cells,parts,nr,seconds=420.)
        live=c.dead==0; per=live.reshape(c.nz,c.nz,-1).sum(2); on=c.on
        k=np.argwhere(live); z=k[:,0]*c.nz+k[:,1]; order=np.lexsort((z,)); k=k[order]; z=z[order]; cut=np.flatnonzero(np.r_[True,np.diff(z)>0,]); 
        lo=np.minimum.reduceat(k[:,2:],cut); hi=np.maximum.reduceat(k[:,2:],cut); size=hi-lo+1
        print(json.dumps(dict(seed=sys.argv[1],parts=parts,rest=nr,why=o["why"],cells=o["cells"],z_reached=int((per>0).sum()),z_on=int(on.sum()),rests_per_z=float(per[per>0].mean()),box_a=float(size[:,0].mean()),box_b=float(size[:,1].mean()),full_box=float((size[:,0]*size[:,1]).mean()),seconds=round(o["seconds"]))),flush=True)


def boxes():
    from numba import njit
    import reach as R
    Z, V = R.Z, R.V
    net={x[1]["seed"]:x for x in R.B.nets()}[int(sys.argv[1])]
    law,rng=Z.program(net),V.key(net[1],977)
    if sys.argv[2]=="wrong": law,far=R.A.other(V.net(net[1]),law,rng,1)
    case=Z.Case(V.net(net[1]),law,rng); orig=R.expand
    @njit
    def fill(places,seen,again):
        n=seen.shape[2]
        for k in range(len(places)):
            p,q=places[k]; a,b,c,d=n,-1,n,-1
            for i in range(n):
                for j in range(n):
                    if seen[p,q,i,j]: a=min(a,i);b=max(b,i);c=min(c,j);d=max(d,j)
            for i in range(a,b+1):
                for j in range(c,d+1):
                    if not seen[p,q,i,j]: seen[p,q,i,j]=1; again[p,q]=1
    def boxed(place,seen,on,again,wrong,*how):
        n=orig(place,seen,on,again,wrong,*how); fill(np.argwhere(again),seen,again); return n
    R.expand=boxed
    c,o=R.reach(case,R.A.Carve(case,case.cells,64,1.),int(sys.argv[3]),int(sys.argv[4]),seconds=1200.)
    o|=dict(seed=sys.argv[1],kind=sys.argv[2])
    if o["why"] is None:
        live=c.dead==0; o["real_in"]=float(c.has(case.z,case.h).mean()); o["left"],o["future"]=c.attack(rng); o["per_z"]=float(live.sum()/ (live.any((2,3))).sum())
    print(json.dumps(o),flush=True)


def wide():
    import forget_look as K
    import hidden as Hd
    import hidden_eval
    rows=json.load(open(RESULTS / "hidden_eval_train.json",encoding="utf8"))+json.load(open(RESULTS / "hidden_train.json",encoding="utf8"))
    task=sys.argv[1]; size,step,out=Hd.TASKS[task]
    for r in [r for r in rows if r["task"]==task][:2]:
        p={k:np.array(v) for k,v in r["net"].items()}; u,go,read=Hd.system(p); rng=np.random.default_rng(1)
        x=Hd.inputs(3000,40,rng) if Hd.inputs.__code__.co_argcount==3 else rng.uniform(-1,1,(3000,40))
        h=np.repeat(u.reshape(1,-1),len(x),0); z=(np.zeros(len(x)),)*size; H=[];Zs=[];X=[];worst=0
        for t in range(40):
            old,z=z,step(z,x[:,t]); h0=h; h=go(h,x[:,t][:,None]); worst=max(worst,abs(np.ravel(read(h))-out(old,z,x[:,t])).max())
            if t>2 and t<39: H.append(h);Zs.append(np.column_stack(z));X.append(x[:,t+1])
        H,Zv,X=np.concatenate(H),np.concatenate(Zs),np.concatenate(X); i=rng.integers(len(H),size=20000); H,Zv,X=H[i],Zv[i],X[i]
        def table(z,deg):
            c=[np.ones(len(z))]; 
            for d in range(1,deg+1): c+=[np.prod([z[:,a] for a in q],0) for q in itertools.combinations_with_replacement(range(z.shape[1]),d)]
            return np.column_stack(c)
        rest={}
        for deg in (2,4):
            E=np.linalg.lstsq(table(Zv,deg),H,rcond=None)[0]; e=H-table(Zv,deg)@E; rest[deg]=e
        e=rest[4]; s=np.linalg.svd(e-e.mean(0),compute_uv=False)/np.sqrt(len(e)); sh=np.linalg.svd(H-H.mean(0),compute_uv=False)/np.sqrt(len(H))
        # slopes of k steps at real states
        A,B,V=p["W"][:-1],p["b"].ravel(),p["V"]; n=len(u)
        def slope(h,x): on=((np.column_stack([h,x])@p["W"]+B)>0).astype(float); return np.einsum("ij,aj,jk->aik",A,on,V,optimize=True)
        m=600; h=H[:m]; J=np.repeat(np.eye(n)[None],m,0); g={}
        for k in range(1,9):
            xx=np.where(rng.random(m)<.5,rng.uniform(-1,1,m),rng.choice([-1.,1.],m)); J=J@slope(h,xx); h=go(h,xx[:,None])
            if k in (1,2,4,8): g[k]=round(float(K.coordinates(J,rng,6.,400)[0]),2)
        print(json.dumps(dict(task=task,variables=size,seed=r["seed"],to_law=round(worst,3),memory_size=round(float(abs(H).max()),2),rest_deg2=round(float(np.abs(rest[2]).max()),3),rest_deg4=round(float(np.abs(e).max()),3),
          rest_directions_99=int(np.searchsorted(np.cumsum(s**2)/np.sum(s**2),.99)+1),memory_directions_99=int(np.searchsorted(np.cumsum(sh**2)/np.sum(sh**2),.99)+1),rest_at_output=round(float(abs(e@p["r"]).max()),3),growth=g)),flush=True)


if __name__ == "__main__":
    dict(halved=halved, boxes=boxes, wide=wide)[sys.argv.pop(1)]()
