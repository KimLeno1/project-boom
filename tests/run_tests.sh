#!/usr/bin/env bash
# Builds and runs every test in tests/. Exits non-zero on any failure.
#
# Two things keep this safe when invoked more than once:
#   - an exclusive lock, so concurrent runs cannot build over each other;
#   - each executable is copied out before it runs, so `goose build`
#     rewriting tests/<name> cannot hit ETXTBSY ("Text file busy").
set -u

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root" || exit 2

command -v goose >/dev/null 2>&1 || { echo "error: goose is not on PATH" >&2; exit 2; }
command -v flock >/dev/null 2>&1 || { echo "error: flock is required" >&2; exit 2; }

exec 9>"$root/.test-runner.lock"
if ! flock -w 600 9; then
    echo "error: another test run kept the lock for 10 minutes" >&2
    exit 2
fi

pass=0
fail=0
rundir="$(mktemp -d "${TMPDIR:-/tmp}/goose-tests.XXXXXX")" || exit 2
trap 'rm -f "$rundir/run"; rmdir "$rundir" 2>/dev/null' EXIT

for f in tests/*_test.goose; do
    echo "=== $f"
    if ! goose check "$f"; then
        echo "CHECK FAILED: $f"
        fail=$((fail + 1))
        continue
    fi
    if ! goose build "$f"; then
        echo "BUILD FAILED: $f"
        fail=$((fail + 1))
        continue
    fi
    exe="${f%.goose}"
    if ! cp -p "$exe" "$rundir/run"; then
        echo "COPY FAILED: $exe"
        fail=$((fail + 1))
        continue
    fi
    if "$rundir/run"; then
        pass=$((pass + 1))
    else
        echo "RUN FAILED: $f"
        fail=$((fail + 1))
    fi
    echo
done

echo "passed=$pass failed=$fail"
[ "$fail" -eq 0 ]
