"""INV-01.07 revision 3, exploratory: why the common battery fails in K1, layer 1. Compares the linear reader with the variables read through the network's own weights."""
import common as C
import directions as D
import method as M
import nets as N
import numpy as np

net=N.hand_built('K1')[0]; prog=D.program(net,('a+b','a*b')); rng=np.random.default_rng([13,0]); W2=net[1][0]
read=C.reader(net,0,'select',prog,np.random.default_rng(12))


def clip(h):
    """Exact variables the network uses: condition, branch for c > 0 and branch for c < 0."""
    w1, w0 = W2[:, 0].copy(), W2[:, 2].copy()
    w1[:2] = w0[:2] = 0
    return h[:, 0] - h[:, 1], h @ w1, h @ w0


def true(h):
    g, f1, f0 = clip(h)
    return g * f1 + (1 - g) * f0


x=N.inputs(rng,3000); h=N.hidden(net,x)[0]
print('clean error: linear reader',np.abs(read(h)-N.output(net,x)).max().round(4),'true weights',np.abs(true(h)-N.output(net,x)).max().round(4))
for c,f in C.CLASSES.items():
    R,_=D.learn(net,0,f,prog,4,rng); a,b=C.interchanges(net,0,[R[:,i*4:i*4+4] for i in range(len(D.ORDER[f]))],rng,6000)
    base,act=N.tail(net,0,a),N.tail(net,0,b); g=clip(b)[0]
    print(c,'linear reader %.3f'%M.score(base,act,base+read(b)-read(a))['balanced'],'variables read with the true weights %.3f'%M.score(base,act,base+true(b)-true(a))['balanced'],'share with the condition off 0/1 by >0.05: %.2f'%np.mean(np.minimum(abs(g),abs(g-1))>.05))
Q=D.retract(rng.normal(size=(32,12))); a,b=C.interchanges(net,0,[Q[:,i*4:i*4+4] for i in range(3)],rng,6000); base,act=N.tail(net,0,a),N.tail(net,0,b); g=clip(b)[0]
print('random','%.3f'%M.score(base,act,base+read(b)-read(a))['balanced'],'%.3f'%M.score(base,act,base+true(b)-true(a))['balanced'],'%.2f'%np.mean(np.minimum(abs(g),abs(g-1))>.05))
