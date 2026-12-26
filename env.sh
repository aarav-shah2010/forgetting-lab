# Usage: source ./env.sh   Put machine-specific paths in env.local.sh (git-ignored).
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
[ -f "$_here/env.local.sh" ] && . "$_here/env.local.sh"
export PY="${PY:-python3}" MNIST_DIR="${MNIST_DIR:-$_here/data}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$_here" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
