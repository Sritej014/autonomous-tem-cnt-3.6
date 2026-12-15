#!/bin/sh
set -eu
solution=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${TEM_PYTHON:-}" ]; then
    interpreter=$TEM_PYTHON
elif [ -x "$solution/.venv/bin/python3" ] && "$solution/.venv/bin/python3" -c 'import numpy, scipy' 2>/dev/null; then
    interpreter="$solution/.venv/bin/python3"
elif [ -x "$HOME/anaconda3/bin/python3" ]; then
    interpreter="$HOME/anaconda3/bin/python3"
else
    interpreter=python3
fi
export PYTHONPATH="$solution/.runtime${PYTHONPATH:+:$PYTHONPATH}"
exec "$interpreter" "$solution/agent.py" "$@"
