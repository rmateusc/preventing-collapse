#!/bin/bash
# Send a push notification to PC_NOTIFY_URL (hpc/config.sh): to test it after setting it up, or at
# the end of your own commands.
#
#   hpc/notify.sh                       # "test from <you> on <node>"
#   hpc/notify.sh "probe finished"
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
if [[ ${1:-} == -h || ${1:-} == --help ]]; then sed -n '2,6p' "$0"; exit 0; fi
if [[ -z $PC_NOTIFY_URL ]]; then
    echo "error: PC_NOTIFY_URL is not set. Add to ~/.bashrc, e.g.:" >&2
    echo "         export PC_NOTIFY_URL=https://ntfy.sh/<long random topic>" >&2
    echo "       then open a new terminal (or: source ~/.bashrc). See hpc/README.md." >&2
    exit 1
fi
if pc_notify "${1:-test from $USER on $(hostname)}" "${2:-}"; then
    echo "sent"
else
    echo "error: could not post to PC_NOTIFY_URL (curl's message above)" >&2
    exit 1
fi
