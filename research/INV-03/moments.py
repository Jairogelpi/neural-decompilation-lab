"""INV-03 (theory/COMMON.md, section 10): attention over ALL the past, of any length, against a program that keeps only averages of the past. Exploratory: one head, key and query of one number, random and not trained."""
import numpy as np
from numpy.polynomial import chebyshev as Ch
rng=np.random.default_rng(0)
# one head on one input: key k(x), value v(x) are smooth functions of the input (small nets), query q(x_t)
def net(seed,size=1.):
    g=np.random.default_rng(seed); W=g.normal(size=(3,8)); X=g.normal(size=8)*1.5; b=g.normal(size=8)
    f=lambda x: np.tanh(x[...,None]*X+b)@W.T/np.sqrt(8)
    return lambda x:(lambda y:(np.tanh(y[...,0]),np.tanh(y[...,1]),np.tanh(y[...,2])*size))(f(x))
for size in (1.,3.,8.):
    for n in (2,4,6,9,14):
        # e^(k q) on |k|<=1,|q|<=size:  sum_j c_j(q) T_j(k);  proved distance from the coefficients (Bessel): 2 sum_{j>=n} I_j(size)
        from scipy.special import iv
        d=2*sum(iv(j,size) for j in range(n,n+60)); low=np.exp(-size)
        proved=2*d/(low) if d<low/2 else np.inf      # |N/D - N'/D'| <= (d + |N/D| d)/D' ... with |v|<=1, D>=low, D'>=low-d
        if np.isfinite(proved): proved=2*d/(low-d)
        worst=0
        for seed in range(6):
            f=net(seed,size); B,L=40,4000
            x=rng.uniform(-1,1,(B,L)); x[::4]=np.sign(x[::4]); x[1::4]=np.sign(np.sin(np.arange(L)/200.))*rng.uniform(0,1,(len(x[1::4]),L))
            k,v,q=f(x)
            T=Ch.chebvander(k,n-1)                                  # (B,L,n)
            t=np.arange(1,L+1)[:,None]
            m=np.cumsum(T,1)/t; mv=np.cumsum(T*v[...,None],1)/t        # the program: 2n averages, whatever the length
            c=np.stack([(1 if j==0 else 2)*iv(j,abs(q))*np.sign(q)**j for j in range(n)],-1)
            app=(c*mv).sum(-1)/(c*m).sum(-1)
            for s in (0,1,5,50,500,2000,L-1):                          # the real softmax over all the past
                w=np.exp(k[:,:s+1]*q[:,s:s+1]); real=(w*v[:,:s+1]).sum(1)/w.sum(1); worst=max(worst,abs(real-app[:,s]).max())
        print(f"query up to {size:3.0f}, {n:2d} averages: seen {worst:.1e}  proved for every length {proved:.1e}")
