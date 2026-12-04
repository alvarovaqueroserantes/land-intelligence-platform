#!/usr/bin/env bash
# Spec 11 — Visual consistency grep gate.
# Flags raw 6-digit hex literals in components/swarm/** and lib/swarm/** that
# should be CSS custom properties or tokens instead.
# Exemptions:
#   • CodeArtifactCard.tsx     — PrismJS syntax highlighting theme (not Platform)
#   • entityTypeColors.ts      — fallback hexes declared next to CSS var reads
#   • predicates.ts            — same
#   • SwarmMap.tsx             — cssVar() calls use hex as the FALLBACK arg
#   • KgMiniMap.tsx             — single MapLibre paint prop (canvas, not a token)
#   • Globals.css              — the :root tokens themselves
#   • tailwind.config.ts       — design tokens defined as hex
#   • ui-v2/**                 — design system (may have brand hex for fills)
#
# Exit 0 = clean; exit 1 = raw hex found (fails CI).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/frontend/src/components/swarm"

EXEMPT_FILES=(
  "CodeArtifactCard.tsx"     # PrismJS syntax highlighting (not Platform)
  "KgMiniMap.tsx"            # MapLibre paint prop
  "kgGraphModel.ts"          # territory palette definition
  "exportArtifact.ts"        # artifact export helper
)

VIOLATIONS=0

check_file() {
  local f="$1"
  local basename
  basename="$(basename "$f")"

  for exempt in "${EXEMPT_FILES[@]}"; do
    [[ "$basename" == "$exempt" ]] && return
  done

  # Match 6-digit hex preceded by a non-var boundary (not inside a CSS var read).
  # We grep for '#[0-9A-Fa-f]{6}' but ignore lines that contain 'cssProp' or 'cssVar'
  # or 'getComputedStyle' or 'ENTITY_TYPE_COLOR' or 'PREDICATE_COLOR' or
  # '--platform-' (the CSS var definition itself).
  local matches
  matches=$(grep -n '#[0-9A-Fa-f]\{6\}' "$f" 2>/dev/null \
    | grep -v 'cssProp\|cssVar\|getComputedStyle\|ENTITY_TYPE_COLOR\|PREDICATE_COLOR\|ENTITY_FALLBACK\|PREDICATE_FALLBACK\|FALLBACK_DEFAULT\|--platform-' \
    || true)

  if [[ -n "$matches" ]]; then
    echo "  $f"
    echo "$matches" | sed 's/^/    /'
    VIOLATIONS=$((VIOLATIONS + $(echo "$matches" | wc -l)))
  fi
}

echo "=== Spec 11: visual consistency grep gate ==="
echo "Scanning $DIR for raw hex literals..."
echo ""

while IFS= read -r -d '' f; do
  check_file "$f"
done < <(find "$DIR" -name '*.tsx' -o -name '*.ts' -print0)

# Also scan lib/swarm
LIB_DIR="$ROOT/frontend/src/lib/swarm"
if [[ -d "$LIB_DIR" ]]; then
  while IFS= read -r -d '' f; do
    lib_basename="$(basename "$f")"
    # exempt the color source files themselves (they define fallbacks)
    [[ "$lib_basename" == "entityTypeColors.ts" || "$lib_basename" == "predicates.ts" ]] && continue
    check_file "$f"
  done < <(find "$LIB_DIR" -name '*.ts' -print0)
fi

echo ""
if [[ $VIOLATIONS -gt 0 ]]; then
  echo "FAIL: $VIOLATIONS raw hex literal(s) found."
  echo "Replace with CSS custom properties (--platform-*) via cssProp() or cssVar() helpers."
  exit 1
else
  echo "PASS: No raw hex literals in components/swarm/ (beyond exemptions)."
  exit 0
fi
