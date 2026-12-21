#!/bin/sh
# Historical whole-build/environment linker: retired under POLICY.md.
set -eu
printf '%s\n' 'This helper is retired: it shared writable build/ and .venv across agents.' 'Use lab new, lab bootstrap and --input-root; see docs/agents/manager.md and POLICY.md.' >&2
exit 1
