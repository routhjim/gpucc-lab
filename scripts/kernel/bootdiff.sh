#!/bin/bash
# Compare two kernel console logs message by message, ignoring timestamps, sizes,
# addresses, the build banner, the clock, and the page count of the per-CPU area (its size depends on how
# each compiler pads and orders per-CPU variables).  Prints lines present in only one of them
# ("<" reference only, ">" test only); exit status 0 when there is no difference.
# Two messages depend on when the kernel runs, not on how it was compiled, and are left out: the
# "used greatest stack depth" line, which the kernel prints from another context in the middle of whatever
# the init is printing (it is cut out together with its line end, so the init's line is whole again), and
# the "hash matches" lines of the PM trace code ("<device>: hash matches", "hash matches <file>:<line>"),
# which compares hashes of device names and of source positions with a number made from the RTC time
# ("Magic number") and so fires in some boots of any kernel, the gcc-built reference included.
# usage: bootdiff.sh <reference boot.log> <test boot.log>
norm() {
  tr -d '\r' < "$1" | perl -0pe 's/\[ *[0-9.]+\] [^\n]{0,40}\(\d+\) used greatest stack depth: \d+ bytes left\n//g' |
    grep -av 'Linux version\|^SeaBIOS\|^Booting from\|iPXE\|^$\|hash matches' |
    sed 's/^\[ *[0-9.]*\] //; s/RTC time: [0-9:]*\(, date: [0-9-]*\)\?/RTC time:/; s/Magic number: [0-9:]*/Magic number:/; s/percpu: Embedded [0-9]* pages/percpu: Embedded N pages/; s/0x[0-9a-fA-F]*//g; s/[0-9][0-9.]* *\(ns\|MHz\|BogoMIPS\|K\|kB\|MB\)\b//g; s/[0-9]\{3,\}//g' | sort
}
diff <(norm "$1") <(norm "$2")
