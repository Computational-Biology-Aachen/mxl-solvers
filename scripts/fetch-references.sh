#!/usr/bin/env bash
# Download the design references listed in docs/references.toml into docs/references/
# (gitignored) as tarballs, without git history. Writes the resolved commit of every
# fetched entry to docs/references.lock (tracked).
#
#   scripts/fetch-references.sh            # every entry
#   scripts/fetch-references.sh diffrax    # only the named entries
#
# Needs: gh (authenticated, for GitHub commit lookup), curl, tar, python3 >= 3.11.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
manifest="$root/docs/references.toml"
dest="$root/docs/references"
lock="$root/docs/references.lock"
mkdir -p "$dest"
touch "$lock"

# name<TAB>host<TAB>repo<TAB>paths(comma-separated)
entries="$(python3 -I - "$manifest" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    refs = tomllib.load(f)["ref"]
for r in refs:
    print("\t".join([r["name"], r["host"], r["repo"], ",".join(r.get("paths", []))]))
PY
)"

want=("$@")
selected() {
  [[ ${#want[@]} -eq 0 ]] && return 0
  local w
  for w in "${want[@]}"; do [[ $w == "$1" ]] && return 0; done
  return 1
}

failed=()
while IFS=$'\t' read -r name host repo paths; do
  selected "$name" || continue
  out="$dest/$name"
  tmp="$(mktemp -d)"
  echo "==> $name ($host:$repo)"
  if [[ $host == github ]]; then
    sha="$(gh api "repos/$repo/commits/HEAD" --jq .sha)"
    patterns=()
    if [[ -n $paths ]]; then
      IFS=, read -ra ps <<<"$paths"
      for p in "${ps[@]}"; do patterns+=("*/$p/*"); done
    fi
    if ! curl -fsSL "https://codeload.github.com/$repo/tar.gz/$sha" \
      | tar xz -C "$tmp" --strip-components=1 --wildcards "${patterns[@]}"; then
      failed+=("$name"); rm -rf "$tmp"; continue
    fi
  else
    enc="${repo//\//%2F}"
    sha="$(curl -fsSL "https://gitlab.com/api/v4/projects/$enc/repository/commits/HEAD" \
      | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["id"])')"
    IFS=, read -ra ps <<<"${paths:-}"
    [[ ${#ps[@]} -eq 0 ]] && ps=("")
    ok=1
    for p in "${ps[@]}"; do
      url="https://gitlab.com/api/v4/projects/$enc/repository/archive.tar.gz?sha=$sha"
      [[ -n $p ]] && url+="&path=$p"
      if ! curl -fsSL "$url" | tar xz -C "$tmp" --strip-components=1; then
        ok=0; break
      fi
    done
    if [[ $ok -eq 0 ]]; then failed+=("$name"); rm -rf "$tmp"; continue; fi
  fi
  rm -rf "$out"
  mv "$tmp" "$out"
  grep -v -P "^\Q$name\E\t" "$lock" >"$lock.new" || true
  printf '%s\t%s\t%s\t%s\n' "$name" "$host:$repo" "$sha" "$(date -u +%F)" >>"$lock.new"
  sort -o "$lock" "$lock.new" && rm "$lock.new"
done <<<"$entries"

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "FAILED: ${failed[*]}" >&2
  exit 1
fi
