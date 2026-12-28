"""python score.py folder group: the counts of MOVED.md, section 2. The kernel counts if its output is there."""
import json, os, re, sys
folder, name = sys.argv[1:3]; R = json.load(open(f"{folder}/{name}.json")); n = len(R); good = []; lean = []; bad = []
for q in R:
    f = f"{folder}/{q['id']}.out"; t = open(f, encoding="utf8").read() if os.path.exists(f) else None
    q["kernel"] = None if t is None else "error" not in t and "sorryAx" not in t and "exit 0" in t and "[propext, Classical.choice, Quot.sound]" in t
    f = f.replace(".out", "_wrong.out"); t = open(f, encoding="utf8").read() if os.path.exists(f) else None
    q["controls"] = None if t is None else re.search(r"\((true|false), \[(.*?)\]", t, re.S).groups() if "exit 0" in t else "failed"
    q["small"] = "eps" in q and q["eps"] <= .15 and q["eps"] <= q["flat"] / 3 and q["moved"] <= .1
    q["base"] = q["before"] is not None and q["before"] <= .15 and q["before"] <= q["flat"] / 3
c = lambda f: sum(bool(f(q)) for q in R)
print(name, n, "| closed", c(lambda q: "eps" in q), "| small in Python", c(lambda q: q["small"]), "| small and kernel", c(lambda q: q["small"] and q["kernel"]), "| kernel yes/no/not run", c(lambda q: q["kernel"]), c(lambda q: q["kernel"] is False), c(lambda q: q["kernel"] is None))
print(" without moving", c(lambda q: q["base"]), "| program over the proved distance", c(lambda q: q.get("along", 0) > q.get("eps", 9)), "| over the limit in 100,000 new streams", c(lambda q: q.get("over", 0) > 0), {q["id"]: q["over"] for q in R if q.get("over")})
w = [q["controls"] for q in R if q["controls"]]; print(" controls run", len(w), "right accepted", sum(a[0] == "true" for a in w), "wrong", sum(a[1].count("alse") for a in w), "wrong ACCEPTED", sum(a[1].count("rue") for a in w))
print(" small:", [q["id"] for q in R if q["small"]]); print(" kernel said no:", [q["id"] for q in R if q["kernel"] is False])
