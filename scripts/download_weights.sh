#!/usr/bin/env bash
# Download the headline checkpoints from the GitHub release into runs/ and verify their SHA-256 checksums.
#   loc1L.pt      multiplication, 3x5 window, 16k steps (the main multiplication model; exact to 1000x1000 digits)
#   lcsz1l.pt     one-layer LCS model with the padded layout, certified exact at every length (docs/CERTIFY.md)
#   loops_mul.pt  multiplication layout compiled from loop code (systolic/tasks/loops.py)
# Usage: bash scripts/download_weights.sh   (OWNER=<github user or org> to use a fork)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="https://github.com/${OWNER:-Euraba}/systolic/releases/download/v1.0"
mkdir -p runs
cat > runs/SHA256SUMS <<'EOF'
fb619ebe4131f2037fde6f8ba3881a955019e9d5e9238f9d1873b5ecc9b47b5e  loc1L.pt
ec82646412109d4fe9c10c04cc418879cab312fdcc0d7baf4940733dc86c1c76  lcsz1l.pt
47770fb28cefd369d16f42bdd1e15c1555706ab091db9c638ab99ec84b48979f  loops_mul.pt
EOF
for f in loc1L.pt lcsz1l.pt loops_mul.pt; do
  echo "downloading $f"
  curl -fL --retry 3 -o "runs/$f.part" "$BASE/$f"
  mv "runs/$f.part" "runs/$f"
done
cd runs
if command -v sha256sum > /dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
