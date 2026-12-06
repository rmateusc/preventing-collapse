#!/bin/bash
# Open, or re-attach to, this project's tmux session on a login node (not needed in an Open OnDemand terminal).
#
#   hpc/tmux.sh            # session "preventing-collapse", started in the clone
#
# Work from inside it, so that a dropped SSH connection (VPN, Duo, laptop sleep) does not kill what
# you were doing: an interactive job (hpc/shell.sh), a `tail -f` on a log, a sequence of
# submissions. Batch jobs survive a dropped connection either way.
# Detach with Ctrl-b d. The session lives on ONE login node, and login.torch.hpc.nyu.edu may send
# your next ssh to another one: this script prints the node's name and keeps it in
# $PC_SCRATCH/tmux_host, so after a reconnect you can check `hostname` and, if it differs, try
# `ssh <that node>` from the login node you landed on.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"
session=preventing-collapse

if [[ -n ${TMUX:-} ]]; then
    echo "already inside tmux (session $(tmux display-message -p '#S') on $(hostname))"
    exit 0
fi
host=$(hostname)
mkdir -p "$PC_SCRATCH"
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "re-attaching to tmux session '$session' on $host"
else
    if [[ -f $PC_SCRATCH/tmux_host && $(<"$PC_SCRATCH/tmux_host") != "$host" ]]; then
        echo "note: the last session was started on $(<"$PC_SCRATCH/tmux_host"); this is $host. Starting a new one here."
    fi
    echo "$host" > "$PC_SCRATCH/tmux_host"
    echo "new tmux session '$session' on $host (detach: Ctrl-b d; re-attach: hpc/tmux.sh on this node)"
    tmux new-session -d -s "$session" -c "$PC_REPO"
fi
exec tmux attach-session -t "=$session"
