"""python split_save.py networks.json index num M k out.pkl"""
import json, pickle, sys, numba as nb
from split import tune
nb.set_num_threads(4); r = [r for r in json.load(open(sys.argv[1])) if r["kind"] == "relu"][int(sys.argv[2])]; q = tune(r["net"], int(sys.argv[5]), eval(sys.argv[3]), int(sys.argv[4])); print(q["coarse"], q["eps"], q["boxes"], r["text"]); q.pop("counts", 0); pickle.dump(q, open(sys.argv[6], "wb"))
