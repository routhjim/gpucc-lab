#!/bin/bash
# What gpucc cannot do with __int128 is an error, never wrong code: refuse128.sh <gpucc> <work directory>
G=$1; W=$2; bad=0
t() { printf 'typedef __int128 S; typedef unsigned __int128 U; S f(S x) { %s }\n' "$2" > $W/r128.c; $G -c $W/r128.c -o $W/r128.o >/dev/null 2>$W/r128.err
      if [ $? = 0 ] || ! grep -q "__int128\|__builtin_\|__atomic" $W/r128.err; then echo "not refused: $1"; bad=1; fi; }
t switch 'switch (x) { case 3: return 1; } return 0;'
t bit-field 'struct { S a : 70; } s; s.a = x; return s.a;'
t "asm operand" '__asm__("nop" : "+r"(x)); return x;'
t "asm pair" 'U r; __asm__("rdtsc" : "=A"(r)); return r;'
t "overflow builtin" 'S r; return __builtin_add_overflow(x, x, &r);'
t atomic 'return __atomic_load_n(&x, 0);'
t "address in an initialiser" 'static S p = (S)(long)&p; return p;'
exit $bad
