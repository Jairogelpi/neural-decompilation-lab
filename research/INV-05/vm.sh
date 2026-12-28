#!/usr/bin/env bash
# PROJECT=my-project research/INV-05/vm.sh : run.sh on one machine of Google Cloud, that deletes itself after HOURS also if this computer is off. As INV-02/vm.sh, with Lean.
# shortcut: the connection has to stay open; for longer runs, start with nohup and collect later.
set -euo pipefail
: "${PROJECT:?say which project: PROJECT=...}"
ZONE=${ZONE:-europe-west1-b} MACHINE=${MACHINE:-n2d-highcpu-16} HOURS=${HOURS:-2}
cd "$(dirname "$0")/../.."
if [ -n "${LOCALAPPDATA:-}" ]; then
  PATH="$PATH:$(cygpath -u "$LOCALAPPDATA")/Google/Cloud SDK/google-cloud-sdk/bin"; export MSYS2_ARG_CONV_EXCL='--command='
fi
name=ndl-$(date +%m%d-%H%M%S) box=$(mktemp -d)
g() { gcloud compute "$@" --project="$PROJECT" --zone="$ZONE" --quiet; }
trap 'g instances delete "$name"; rm -rf "$box"' EXIT
g instances create "$name" --machine-type="$MACHINE" --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=40GB \
  --metadata=enable-guest-attributes=TRUE --no-service-account --no-scopes --max-run-duration="${HOURS}h" --instance-termination-action=DELETE
tar czf "$box/code.tgz" --exclude=__pycache__ --exclude=.lake research/INV-03 research/INV-04 research/INV-05 tests theory
for _ in $(seq 20); do g ssh "$name" --command=true && break; sleep 5; done
(cd "$box" && g scp code.tgz "$name:code.tgz")
g ssh "$name" --command='set -e; sudo apt-get -qq update; sudo apt-get -qq install -y git curl >/dev/null; mkdir ndl; tar xzf code.tgz -C ndl
  curl -LsSf https://astral.sh/uv/install.sh | sh; ~/.local/bin/uv venv -q -p 3.14 env; ~/.local/bin/uv pip install -q -p env numpy==2.5.5 scipy numba pytest; ~/.local/bin/uv pip install -q -p env torch --index-url https://download.pytorch.org/whl/cpu
  curl -LsSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y --default-toolchain none'
g ssh "$name" --command='cd ndl && PY=$HOME/env/bin/python bash research/INV-05/run.sh' || echo "run.sh said no: see the results"
g ssh "$name" --command='cd ndl && tar czf ../results.tgz research/INV-05/results'
(cd "$box" && g scp "$name:results.tgz" results.tgz); tar xzvf "$box/results.tgz"
