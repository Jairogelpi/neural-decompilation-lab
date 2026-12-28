"""INV-03 (theory/COMMON.md, section 9): what has to be remembered, without looking at the memory: how each of the last 8 inputs moves each of the next 8 answers, and the singular values of that table, over real sequences. Two machines with the same answers give the same, whatever they are made of.
Usage: python past_future.py nest_eval 0"""
import sys,json
from lens import *
def hankel(step,first,c,smooth,many=1500,long=20,past=8,ahead=8):
    rng=np.random.default_rng(0); X=pushes(rng,long+ahead,1,many); m=len(first)
    def answers(X):
        h=np.repeat(first[:,None],many,1).astype(X.dtype); out=[]
        for t in range(long+ahead):
            h=step(h,X[t])
            if t>=long: out.append(c@h)
        return np.array(out)
    H=[]
    for k in range(past):
        if smooth: Y=X.astype(complex); Y[long-1-k]+=1e-30j; H.append(answers(Y).imag/1e-30)
        else:
            a,b=X.copy(),X.copy(); a[long-1-k]+=1e-5; b[long-1-k]-=1e-5; H.append((answers(a)-answers(b))/2e-5)
    s=np.linalg.svd(np.array(H).transpose(2,1,0)*.67,compute_uv=False)
    return np.sqrt((s**2).mean(0))[:4].round(5).tolist()
if __name__=="__main__":
    r=json.loads((D.RESULTS/f"{sys.argv[1]}.json").read_text())[int(sys.argv[2])]; net,smooth=opened(r)
    print(json.dumps(dict(kind=r["kind"],seed=r["seed"],learned=r["error"],matters=hankel(*net[:3],smooth),law=hankel(*law_step(r["rule"]),True) if not r["rule"]["odd"] else None)))
