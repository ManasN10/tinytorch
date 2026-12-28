#!/bin/sh
# Everything that must hold before a release, on a fresh clone in a temporary folder.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

echo "1/5 fresh clone"
test -z "$(git -C "$root" status --porcelain)" || { echo "commit your changes first"; exit 1; }
git clone -q "$root" "$work/tinytorch"
cd "$work/tinytorch"

echo "2/5 make setup, make verify, make demo"
for target in setup verify demo; do
  make "$target" > "$work/$target.log" 2>&1 || { tail -50 "$work/$target.log"; exit 1; }
done
tail -4 "$work/demo.log"

echo "3/5 README and results files agree, AI assistance note is the last line"
.venv/bin/python scripts/check_readme.py

echo "4/5 no secrets, private files or personal paths in any commit"
if git log --all -p --format= | grep -nE \
  '^\+.*(ghp_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9]|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY|/Users/[a-z])'; then
  echo "found the lines above in the history"; exit 1
fi
if git log --all --name-only --format= | grep -E '(^|/)(\.env|HUMAN_TODO\.md)$'; then
  echo "private file in the history"; exit 1
fi

echo "5/5 pip install works on its own, without PyTorch"
uv venv -q --python 3.13 "$work/clean"
uv pip install -q -p "$work/clean" .
cd /
PYTHONPATH= "$work/clean/bin/python" -c "
import sys, tinytorch as tt
x = tt.tensor([1.0, 2.0], requires_grad=True)
(x * x).sum().backward()
assert x.grad.numpy().tolist() == [2, 4] and 'torch' not in sys.modules"
echo "release check passed"
