#!/bin/bash
# fetch.sh DIR: the repositories of sources.txt into DIR/<owner>__<name>, newest commit only, and only the source, licence and readme files.
# Nothing of them is run: no hooks, no submodules, no large-file filters, links are written as plain files. DIR/commits.tsv says what was taken.
# A repository that is there already stays at its commit.
set -u; D=${1:?directory}; H=$(cd "$(dirname "$0")" && pwd); mkdir -p "$D"; export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
grep -v '^#' "$H/sources.txt" | while read -r part repo family; do
  t=$D/${repo/\//__}; [ -e "$t/.git/done" ] && continue
  rm -rf "$t"
  git -c core.hooksPath=/dev/null clone -q --depth 1 --no-tags --single-branch --no-checkout --filter=blob:none "https://github.com/$repo" "$t" || { echo "FAILED $repo"; continue; }
  git -C "$t" config core.hooksPath /dev/null; git -C "$t" config core.symlinks false
  git -C "$t" sparse-checkout set --no-cone '*.c' '*.h' '*.cc' '*.cpp' '*.cxx' '*.C' '*.hh' '*.hpp' '*.hxx' '*.inl' '*.inc' '*.cu' '*.cuh' '*.hip' '*.cl' 'LICENSE*' 'LICENCE*' 'COPYING*' 'COPYRIGHT*' 'license*' 'README*'
  timeout 900 git -C "$t" checkout -q || { echo "FAILED checkout $repo"; continue; }
  touch "$t/.git/done"
  printf '%s\t%s\t%s\t%s\n' "$part" "$repo" "$family" "$(git -C "$t" rev-parse HEAD)" >> "$D/commits.tsv"
done
