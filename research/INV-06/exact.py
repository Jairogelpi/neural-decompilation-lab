"""python exact.py results/x.json anycheck : after the run of nets.py, that counts what the chip rounds, the same networks with a chip that does not err. How many digits then. Eight wrong copies for each one."""
import json, sys
from pathlib import Path
import numpy as np, nets, torch
def main(path, check):
    a = json.loads(Path(path).read_text()); kind = a["kind"]; net = nets.torch_net(kind, a["n"], c=a.get("c", 1e-5)).double(); net.load_state_dict(torch.load(path + ".pt")); found = []; usual = nets.bounds
    for T in [16] if kind == "transformer" else [None] if a.get("price") else [1, 2, 4, 8]:
        N = nets.write_as_net(kind, net, T); x = np.random.default_rng(1).integers(0, 96, (3, T) if T else (200, 1))
        for chip in (1e-12, 0.): nets.bounds = lambda N, P: usual(N, P, chip); found.append(dict(nets.digits(f"{T or 'every'} letters, chip {chip}", N, check, most=60, wrong=8, texts=x), chip=chip))
    a["after"] = found; Path(path).write_text(json.dumps(a, indent=0))
if __name__ == "__main__": main(*sys.argv[1:])
