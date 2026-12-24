# Read one experiment at a time from the YAML planner. No stage reads the macro config.
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
if [[ -n ${PYTHON:-} ]]; then
    hash -p "$PYTHON" python
fi

run_experiments() {
    local inference prefix name input_mode instruction_mode model_name reference settings
    local review resume preview count option field status failed=""
    while IFS= read -r -d '' inference; do
        for field in prefix name input_mode instruction_mode model_name reference settings review resume preview count; do
            IFS= read -r -d '' "$field" || { printf 'Incomplete evaluation plan\n' >&2; return 2; }
        done
        # Extra stage 1 options only, e.g. --limit or a custom input template.
        set --
        while (( count > 0 )); do
            IFS= read -r -d '' option || return 2
            set -- "$@" "$option"
            count=$((count - 1))
        done

        # Stop the current experiment on failure. Continue independent models.
        set +e
        (
            set -e
            run_experiment "$@"
        ) </dev/null
        status=$?
        set -e
        if (( status != 0 )); then
            printf 'Stopped %s (exit %s)\n' "$name" "$status" >&2
            failed+="${failed:+, }$name"
        fi
    done
    if [[ -n $failed ]]; then
        printf 'Failed experiments: %s\n' "$failed" >&2
        return 1
    fi
}
