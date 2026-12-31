#!/bin/bash
# usage: mkinitrd.sh <out.cpio.gz>     Builds the static init (init.c) into a one-file initramfs.
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1")
tmp=$(mktemp -d "${out}.XXXXXX")
gcc -O1 -static -nostdlib -ffreestanding -fno-stack-protector -fno-pie -no-pie -o "$tmp/init" "$here/init.c"
(cd "$tmp" && echo init | cpio -o -H newc 2>/dev/null | gzip -9 > "$out")
rm -rf "$tmp"
