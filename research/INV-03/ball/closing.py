"""The sets that close, one for each class of recent inputs. python closing.py nets.json index pieces out.pkl   (pieces: of each past input, the newest first)"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/tube")); import onestep3 as O
r = json.load(open(sys.argv[1]))[int(sys.argv[2])]; got = {}
O.check = lambda tag, r_, R, C, g, P, T, Ti, m, co, ep: got.update(R=R, C=C, g=g, P=P, T=T, Ti=Ti, m=m, co=co, ep=ep)
O.main(r["net"], eval(sys.argv[3]), 45, str(r["seed"]), r)
if got: pickle.dump(got, open(sys.argv[4], "wb")); print("saved")
else: print("not closed")
