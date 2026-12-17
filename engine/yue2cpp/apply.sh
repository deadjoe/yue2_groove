#!/usr/bin/env bash
# Put GROOVE's patches on a yue2.cpp checkout: apply.sh <yue2.cpp directory>
#
# The checkout must be clean and at the commit PIN names; ANY_REF=1 tries the patches on
# another one (the first step of an upgrade, see README.md). Nothing is changed unless every
# patch applies.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="${1:?usage: apply.sh <yue2.cpp directory>}"
# shellcheck source=PIN
. "$here/PIN"

head="$(git -C "$tree" rev-parse HEAD)"
if [ "$head" != "$YUE2CPP_REF" ] && [ -z "${ANY_REF:-}" ]; then
  echo "yue2.cpp is at $head, PIN names $YUE2CPP_REF" >&2
  exit 1
fi
if ! git -C "$tree" diff --quiet HEAD --; then
  echo "$tree has local changes" >&2
  exit 1
fi
# one call for the whole series: git checks all of it before it writes anything
git -C "$tree" apply --whitespace=nowarn "$here"/patches/*.patch
# tools/version.cmake appends this to the commit the binaries report
echo "$YUE2CPP_PATCHES" > "$tree/PATCHES"
echo "yue2.cpp ${head:0:7}-$YUE2CPP_PATCHES"
