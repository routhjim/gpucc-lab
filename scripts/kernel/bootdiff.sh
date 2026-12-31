#!/bin/bash
# Compare two kernel console logs message by message, ignoring timestamps, sizes,
# addresses, the build banner, the clock, and the page count of the per-CPU area (its size depends on how
# each compiler pads and orders per-CPU variables).  Prints lines present in only one of them
# ("<" reference only, ">" test only); exit status 0 when there is no difference.
# usage: bootdiff.sh <reference boot.log> <test boot.log>
norm() {
  tr -d '\r' < "$1" | grep -av 'Linux version\|^SeaBIOS\|^Booting from\|iPXE\|^$' |
    sed 's/^\[ *[0-9.]*\] //; s/RTC time: [0-9:]*/RTC time:/; s/percpu: Embedded [0-9]* pages/percpu: Embedded N pages/; s/0x[0-9a-fA-F]*//g; s/[0-9][0-9.]* *\(ns\|MHz\|BogoMIPS\|K\|kB\|MB\)\b//g; s/[0-9]\{3,\}//g' | sort
}
diff <(norm "$1") <(norm "$2")
