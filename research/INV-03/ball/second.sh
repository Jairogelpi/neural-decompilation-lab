# The second method of BALL.md (section 4). It is the first with four changes, made here so that they can be seen. bash second.sh out_dir
set -e; here=$(cd "$(dirname "$0")"; pwd); mkdir -p "$1"; cd "$1"
change() { grep -qF "$2" "$1" || { echo "not found: $2"; exit 1; }; python3 - "$1" "$2" "$3" <<'P'
import sys; f, a, b = sys.argv[1:]; s = open(f, encoding="utf8").read(); assert s.count(a) >= 1; open(f, "w", encoding="utf8").write(s.replace(a, b))
P
}
cp "$here"/{onestep3,closing,ball,ball_lean,tube,rank}.py .
change closing.py 'sys.path.insert(0, os.path.expanduser("~/tube")); ' ''                 # (0) nothing: only where the file is
change closing.py ', 45, ' ', 60, '                                                        # (1) sets that grow slower, and more rounds
change onestep3.py 'F * 1.15 + floor' 'F * 1.08 + floor'
change onestep3.py '1e-9 * np.eye(N); Lc' '1e-6 * np.eye(N); Lc'                            # (2) a search that stopped with an error
change ball.py 'B0 = 2.0 ** -14' 'B0 = 2.0 ** -17'                                          # (3) less room for rounding
change ball_lean.py '2 ** 14' '2 ** 17'
change ball_lean.py 'b["rho"] * 1.002 + 2e-5' 'b["rho"] * 1.02 + 2e-5'                      # (4) the bound that Lean needs, asked to Lean in the 48 worst classes
change ball_lean.py 'float(r20(b["eps"] * 1.003 + 1e-4))' 'float(r20(float(__import__("os").environ.get("EPS", b["eps"] * 1.02 + 1e-4))))'
cat onestep3.py closing.py ball.py ball_lean.py rank.py | sha256sum
