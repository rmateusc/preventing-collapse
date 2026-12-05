#!/bin/bash
# Owner-executed submission/accounting gates. Never launches downstream jobs itself.
set -euo pipefail
usage() {
    echo 'Usage: bash scripts/hpc/job_control.sh submit NEW_RECORD_DIR -- SBATCH_ARGS...'
    echo '       bash scripts/hpc/job_control.sh require-completed RECORD_DIR'
}
fail() { echo "$*" >&2; exit 1; }
if [[ "${1:-}" == --help ]]; then usage; exit 0; fi
(($# >= 2)) || { usage >&2; exit 2; }
mode=$1
record=$2
shift 2
case "$mode" in
    submit)
        [[ "${1:-}" == -- ]] || { usage >&2; exit 2; }
        shift
        (($#)) || { usage >&2; exit 2; }
        command -v sbatch >/dev/null || fail 'sbatch is required; run only in an authorized HPC session'
        mkdir -p "$(dirname "$record")"
        mkdir "$record" || fail 'Submission record exists; choose a fresh run directory'
        printf '%q ' sbatch --parsable "$@" > "$record/command.txt"
        printf '\n' >> "$record/command.txt"
        if reply=$(sbatch --parsable "$@" 2> "$record/submission.stderr"); then
            printf '%s\n' "$reply" > "$record/submission.response"
        else
            cat "$record/submission.stderr" >&2
            fail 'Submission failed; no job_id recorded and no downstream work started'
        fi
        [[ "$reply" =~ ^([1-9][0-9]*)(\;[A-Za-z0-9_.-]+)?$ ]] || fail 'Invalid sbatch response; no job_id recorded; inspect submission.response'
        job_id=${BASH_REMATCH[1]}
        echo "Accepted Slurm job $job_id" >&2
        printf '%s\n' "$job_id" > "$record/job_id.partial"
        mv "$record/job_id.partial" "$record/job_id"
        printf '%s\n' "$job_id"
        ;;
    require-completed)
        (($# == 0)) || { usage >&2; exit 2; }
        [[ -r "$record/job_id" ]] || fail 'No valid upstream submission record; do not submit dependent work'
        job_id=$(cat "$record/job_id")
        [[ "$job_id" =~ ^[1-9][0-9]*$ ]] || fail 'Invalid recorded upstream job ID'
        command -v sacct >/dev/null || fail 'sacct is required'
        accounting=$(sacct -X -n -P -j "$job_id" --format=JobIDRaw,State%40,ExitCode) || fail 'Cannot read upstream accounting'
        matches=0
        state=''
        exit_code=''
        while IFS='|' read -r row_id row_state row_exit remainder; do
            row_id=${row_id//[[:space:]]/}
            if [[ "$row_id" == "$job_id" ]]; then
                matches=$((matches + 1))
                state=${row_state//[[:space:]]/}
                exit_code=${row_exit//[[:space:]]/}
            fi
        done <<< "$accounting"
        [[ "$matches" == 1 ]] || fail 'Upstream accounting is missing/ambiguous; inspect it before proceeding'
        [[ "$state" == COMPLETED && "$exit_code" == 0:0 ]] || fail "Upstream job $job_id is $state ($exit_code); do not submit dependent work"
        echo "Upstream job $job_id completed with exit code 0:0"
        ;;
    *) usage >&2; exit 2 ;;
esac
