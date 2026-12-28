"""python depth.py : exploratory, on the text to validate. How many of the last letters decide what the network says? At each place the last n letters stay and all the ones before are changed for those of 8 other places.
A rule "after these n letters, it says this" is good there if in the 8 the answer is near the true one: KL of .05 or less, or the same next letter."""
import json
import numpy as np, torch
from short import HERE, TEACHER, go, put, text
def main(places=400, others=8, L=160):
    torch.set_num_threads(4); torch.set_grad_enabled(False); net = put([(W.numpy(), b.numpy()) for W, b in torch.load(TEACHER)]); va = text.data()[1]; g = np.random.default_rng(41); cutat = lambda n: torch.tensor(va[g.integers(0, len(va) - L, n)[:, None] + np.arange(L)])
    say = lambda q: torch.cat([go(net, p)[0][:, -1].log_softmax(-1) for p in q.split(400)]); x = cutat(places); true = say(x); a = {}; depth = {k: np.full(places, 99) for k in ("kl", "letter")}
    for n in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32):
        y = cutat(places * others); y[:, -n:] = x.repeat_interleave(others, 0)[:, -n:]; p, t = say(y), true.repeat_interleave(others, 0); kl = (t.exp() * (t - p)).sum(-1).reshape(places, others); same = (t.argmax(-1) == p.argmax(-1)).reshape(places, others)
        for k, ok in (("kl", (kl <= .05).all(1).numpy()), ("letter", same.all(1).numpy())): depth[k][ok & (depth[k] == 99)] = n
        a[n] = dict(kl=float(kl.mean()), same=float(same.float().mean()), rule_kl=float((depth["kl"] <= n).mean()), rule_letter=float((depth["letter"] <= n).mean()), different=len({bytes(q.numpy().tobytes()) for q in x[:, -n:]})); print(n, *(f"{k} {v:.3g}" for k, v in a[n].items()), flush=True)
    (HERE / "results/depth.json").write_text(json.dumps(a, indent=1))
if __name__ == "__main__": main()
