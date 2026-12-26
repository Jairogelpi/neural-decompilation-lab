"""Damped swing: who goes away from the rule, the program or the network, and with which inputs? A look on the laptop (SHARP.md, section 20). The errors of the network are the largest found, not bounds."""
import numpy as np, reach as R
V,H=R.V,R.S.H
true=V.true_law("damped swing")
imp=np.zeros((1,61)); imp[0,0]=1; g=H.run_alone(true,imp)[1][0]
rng=np.random.default_rng(0)
def states(x):
    z,out=np.zeros((len(x),2)),[]
    for t in range(x.shape[1]): z=(H.features(z,x[:,t])@true)[:,:2]; out.append(z)
    return np.array(out)
def size(z): return abs(z).max((0,1)).round(2)
print("largest z: uniform random sequences of 12 and 60 steps", size(states(rng.uniform(-1,1,(4000,12)))), size(states(rng.uniform(-1,1,(4000,60)))), "| inputs that push in time", size(states(np.sign(g[::-1])[None,:]*1.)))
nets={n[1]["seed"]:n for n in R.undecided() if n[1]["task"]=="damped swing"}
for seed,net in nets.items():
    law=R.Z.program(net); assert abs(law[[0,4,5,6,7,8,9]]).max()==0        # linear: the worst input of any length is known, and the sum below is exact but for a tail under 1e-40
    push=np.zeros((1,400)); push[0,0]=1
    print(seed,'program against rule, any input and length, part of the limit:',round(float(abs(H.run_alone(law,push)[1]-H.run_alone(true,push)[1]).sum()/.15),5))
    p=V.net(net[1]); s=H.system(p); line=[]
    for top in (1.,.9,.8,.7,.6,.5):
        # greedy and random starts improved by changing one input at a time: a lower bound of the worst
        x=rng.uniform(-top,top,(400,40)); x[:200]=top*np.sign(x[:200]); x[0]=top*np.sign(g[:40][::-1]); x[1]=-x[0]
        def far(x): return abs(H.play(s,H.begin(s,len(x)),x)[1]-H.run_alone(true,x)[1]).max(1)/.15
        f=far(x); keep=np.argsort(-f)[:12]; x,f=x[keep],f[keep]
        for turn in range(2):
            for t in range(40):
                y=np.repeat(x,5,0); y[:,t]=np.tile(np.linspace(-top,top,5),len(x)); q=far(y).reshape(-1,5); b=q.argmax(1); better=q.max(1)>f
                x[better,t]=np.linspace(-top,top,5)[b[better]]; f=np.maximum(f,q.max(1))
        line.append((top,round(float(f.max()),2),float(abs(states(x[f.argmax()][None])).max().round(2))))
    print(seed,"(input range, worst error / limit, largest z there):",line,flush=True)
