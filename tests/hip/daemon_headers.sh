#!/bin/bash
# The daemon keeps files and the answer "no such file": headers that appear, change and disappear between requests:
# daemon_headers.sh <gpucc> <work directory>
# The daemon would keep the GPU lock for as long as it lives and block every other compile: it and its clients run
# without the lock, and it is ended on every way out.
G=$(realpath $1); W=$(realpath $2)/daemonh; C=$(dirname $G)/gpucc-client; bad=0
rm -rf $W; mkdir -p $W/inc1 $W/inc2 $W/src; export GPUCC_DAEMON_SOCK=$W/s
export GPUCC_GPU_LOCK=none; cd $W/src   # (a lock library that takes "none" for a file name makes that file here)
D=; trap '[ -n "$D" ] && kill $D 2>/dev/null && { sleep 0.3; kill -9 $D 2>/dev/null; }; :' EXIT
trap 'exit 1' INT TERM HUP
$G --daemon --daemon-sock $W/s > $W/daemon.log 2>&1 & D=$!
for i in $(seq 100); do [ -S $W/s ] && break; sleep 0.1; done
[ -S $W/s ] || { echo "the daemon did not start"; exit 1; }
# t <what> <expected value of v, or "error"> <options...>
t() { local what=$1 want=$2 got rc; shift 2; rm -f d.o f.o
      $C -c "$@" a.c -o d.o > d.err 2>&1; rc=$?
      [ -s d.o ] && got=$(objdump -s -j .rodata -j .data d.o | awk '/^ 0000/ {print $2}') || got=error
      [ $want = error ] || want=$(printf '%02x000000' $want)
      [ "$got" = "$want" ] || { echo "$what: $got (exit code $rc) instead of $want: $(head -2 d.err)"; bad=1; }
      [ $want = error ] && [ $rc = 0 ] && { echo "$what: exit code 0"; bad=1; } }
I="-I$W/inc1 -I$W/inc2"
echo '#include "h.h"
const int v = V;' > a.c
t "no header yet" error $I
t "no header yet, again" error $I
echo '#define V 1' > ../inc2/h.h;            t "the header appears" 1 $I
echo '#define V 2' > ../inc1/h.h;            t "one appears in front of it" 2 $I
echo '#define V 3' > h.h;                    t "one appears beside the file" 3 $I
rm h.h;                                      t "that one disappears" 2 $I
echo '#define V 4' > ../inc1/h.h;            t "the header changes" 4 $I
rm ../inc1/h.h;                              t "the first directory's disappears" 1 $I
rm ../inc2/h.h;                              t "the last one disappears" error $I
echo '#define V 5' > ../inc2/h.h;            t "it comes back" 5 $I
echo '#include "g.h"' > ../inc2/h.h;         t "it includes one that is not there" error $I
mkdir -p ../inc3; t "a directory without it" error $I -I$W/inc3
echo '#define V 6' > ../inc3/g.h;            t "the nested one appears" 6 $I -I$W/inc3
rm -r ../inc3;                               t "its directory disappears" error $I -I$W/inc3
mkdir ../inc3; echo '#define V 7' > ../inc3/g.h; t "the directory comes back" 7 $I -I$W/inc3
echo 'const int v = V;' > a.c
t "-include of a missing file" error -include pre.h
echo '#define V 8' > pre.h;                  t "-include, the file appears" 8 -include pre.h
rm pre.h;                                    t "-include, it disappears" error -include pre.h
echo '#if __has_include("o.h")
const int v = 9;
#else
const int v = 1;
#endif' > a.c
t "__has_include, no file" 1 $I
echo > ../inc2/o.h;                          t "__has_include, the file appears" 9 $I
rm ../inc2/o.h;                              t "__has_include, it disappears" 1 $I
timeout 10 $C --daemon-stop > /dev/null 2>&1 || { echo "--daemon-stop failed"; bad=1; }
for i in $(seq 30); do kill -0 $D 2>/dev/null || { D=; break; }; sleep 0.1; done
[ -z "$D" ] || { echo "the daemon did not stop"; bad=1; }
exit $bad
