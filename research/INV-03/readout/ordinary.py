"""Ordinary networks with the usual recipe (sealed.py), a new seed, only ReLU. Nothing is asked of their memory."""
import json, os, sys; sys.path.insert(0, os.environ["INV03"])
from multiprocessing import Pool
import sealed
if __name__ == "__main__":
    seed, laws, cores, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rows = []
    with Pool(cores) as P:
        for r in P.imap_unordered(sealed.train, [j for j in sealed.jobs(seed, laws, 0) if j[0] == "relu"], chunksize=1):
            rows.append(r); json.dump(sorted(rows, key=lambda r: r["seed"]), open(out, "w")); print(len(rows), r["seconds"], flush=True)
