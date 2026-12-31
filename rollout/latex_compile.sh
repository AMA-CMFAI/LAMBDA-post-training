#!/bin/bash
# The production image still contains the actual engines under /usr/bin.
set -u

engine=${0##*/}
case "$engine" in
    xelatex|pdflatex|lualatex) compiler="/usr/bin/$engine" ;;
    *) printf 'Unexpected LaTeX engine: %s\n' "$engine" >&2; exit 64 ;;
esac

diagnostics=${LAMBDA_LATEX_DIAGNOSTICS:-}
if [[ -z "$diagnostics" || ! -d "$diagnostics" ]]; then
    exec "$compiler" -halt-on-error -interaction=nonstopmode "$@" </dev/null
fi

capture=$(mktemp -d /tmp/lambda-tex.XXXXXX) || exit 1
trap 'rm -rf -- "$capture"' EXIT
"$compiler" -halt-on-error -interaction=nonstopmode "$@" </dev/null >"$capture/stdout" 2>"$capture/stderr"
status=$?

# Record the engine outcome before the caller can filter or redirect it.
record=$(mktemp "$diagnostics/.tex-XXXXXX") || record=
if [[ -n "$record" ]]; then
    {
        printf '%s\n' "$status"
        if ((status != 0)); then
            printf '%s compilation failed (exit %s)\n' "$engine" "$status"
            reason=$(awk '/^! |^l\.[0-9]+ |:[0-9]+: / {print substr($0, 1, 400); if (++n == 3) exit}' \
                "$capture/stdout" "$capture/stderr")
            if [[ -n "$reason" ]]; then
                printf '%s\n' "$reason"
            else
                tail -n 5 "$capture/stdout" "$capture/stderr" | cut -c1-400
            fi
        fi
    } >"$record"
    mv -- "$record" "$diagnostics/tex-${record##*.tex-}.result"
fi
cat "$capture/stderr" >&2
cat "$capture/stdout"
exit "$status"
