#!/bin/bash
# Compare two kernel console logs message by message, ignoring timestamps, sizes,
# addresses and the build banner.  Prints lines present in only one of them
# ("<" reference only, ">" test only); exit status 0 when there is no difference.
# usage: bootdiff.sh <reference boot.log> <test boot.log>
norm() {
  tr -d '\r' < "$1" | grep -av 'Linux version\|^SeaBIOS\|^Booting from\|iPXE\|^$' |
    sed 's/^\[ *[0-9.]*\] //; s/0x[0-9a-fA-F]*//g; s/[0-9][0-9.]* *\(ns\|MHz\|BogoMIPS\|K\|kB\|MB\)\b//g; s/[0-9]\{3,\}//g' | sort
}
diff <(norm "$1") <(norm "$2")
