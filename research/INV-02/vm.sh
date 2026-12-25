#!/usr/bin/env bash
# Runs jobs of modal_exploratory.py on one machine of Google Cloud, brings the results back and deletes the machine.
# Usage: PROJECT=my-project research/INV-02/vm.sh tests "kept hybrid"   (jobs inside one pair of quotes run at the same time)
# The machine deletes itself after HOURS, also if this computer is switched off.
# The jobs stop 10 minutes before that, so that there is time to bring what they have saved.
# shortcut: the connection has to stay open; for runs of many hours, start them with nohup and collect later.
set -euo pipefail
: "${PROJECT:?say which project: PROJECT=...}"
ZONE=${ZONE:-europe-west1-b} MACHINE=${MACHINE:-n2d-highcpu-8} HOURS=${HOURS:-1}
cd "$(dirname "$0")/../.."
if [ -n "${LOCALAPPDATA:-}" ]; then     # Git Bash on Windows: find gcloud, and leave the paths of the machine as they are
  PATH="$PATH:$(cygpath -u "$LOCALAPPDATA")/Google/Cloud SDK/google-cloud-sdk/bin"
  export MSYS2_ARG_CONV_EXCL='--command='
fi
name=ndl-$(date +%m%d-%H%M%S) box=$(mktemp -d)
g() { gcloud compute "$@" --project="$PROJECT" --zone="$ZONE" --quiet; }
trap 'g instances delete "$name"; rm -rf "$box"' EXIT
g instances create "$name" --machine-type="$MACHINE" --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=20GB \
  --metadata=enable-guest-attributes=TRUE --no-service-account --no-scopes --max-run-duration="${HOURS}h" --instance-termination-action=DELETE
ip=$(gcloud compute instances describe "$name" --project="$PROJECT" --zone="$ZONE" --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
[ -z "${LOCALAPPDATA:-}" ] || MSYS2_ARG_CONV_EXCL='*' reg delete 'HKCU\Software\SimonTatham\PuTTY\SshHostKeys' /v "ssh-ed25519@22:$ip" /f >/dev/null 2>&1 || true   # an address that an older machine had: its key stops the connection
tar czf "$box/code.tgz" --exclude=__pycache__ research tests
for i in $(seq 20); do g ssh "$name" --command=true && break; sleep 5; done
(cd "$box" && g scp code.tgz "$name:code.tgz")
g ssh "$name" --command='set -e; mkdir ndl; tar xzf code.tgz -C ndl; touch start; curl -LsSf https://astral.sh/uv/install.sh | sh
  ~/.local/bin/uv venv -q -p 3.14 env; ~/.local/bin/uv pip install -q -p env numpy==2.5.5 scipy numba pytest pytest-xdist z3-solver modal'
status=0
for what in "$@"; do
  g ssh "$name" --command="cd ndl && printf '%s\n' $what | xargs -P 8 -I{} timeout $((HOURS * 3600 - 600)) ../env/bin/python -W ignore research/INV-02/on_vm.py {}" || { status=$?; echo "FAILED: $what"; break; }
done
g ssh "$name" --command='cd ndl && find research -path "*/results/*.json" -newer ../start -print0 | tar czf ../results.tgz --null -T -'
(cd "$box" && g scp "$name:results.tgz" results.tgz)
tar xzvf "$box/results.tgz"
exit $status
