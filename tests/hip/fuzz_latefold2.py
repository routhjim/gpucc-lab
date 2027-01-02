#!/usr/bin/env python3
"""fuzz_latefold2.py <seed> [functions]: random C for src/gpu_ir_latefold2.cuh and gpu_ir_licm64.cuh's neighbours: hashes (shift, multiply, shift), masks in
front of narrow stores, x & (x - 1) with its result tested, post-increments in subscripts, cuts to 8, 16, 32 bits of shifted values, rotates
of 8, 16, 32, 64 bits by hand, counts like 64 - a - b. Prints a program; compare its output with gcc's."""
import random, sys
R = random.Random(int(sys.argv[1])); N = int(sys.argv[2]) if len(sys.argv) > 2 else 30
U = ["u8", "u16", "u32", "u64"]; W = {"u8": 8, "u16": 16, "u32": 32, "u64": 64}
print("""#include <stdio.h>
#include <string.h>
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned u32; typedef unsigned long long u64;
static u8 B[4200]; static u16 H[1100]; static u32 T[1100]; static u64 Q[600];
static inline u64 rd64(const void* p) { u64 v; memcpy(&v, p, 8); return v; }
static inline u32 rd32(const void* p) { u32 v; memcpy(&v, p, 4); return v; }
static inline u32 ctz(u64 x) { return (u32)__builtin_ctzll(x); }
static inline u16 ror16(u16 v, u32 c) { c &= 15; return (u16)((v >> c) | (u16)(v << ((0u - c) & 15))); }
static inline u8 ror8(u8 v, u32 c) { c &= 7; return (u8)((v >> c) | (v << ((0u - c) & 7))); }
static inline u32 ror32(u32 v, u32 c) { c &= 31; return (v >> c) | (v << ((0u - c) & 31)); }
static inline u64 ror64(u64 v, u32 c) { c &= 63; return (v >> c) | (v << ((0u - c) & 63)); }
static u64 seed = 88172645463325252ull; static u64 rnd(void) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }""")
LV = 0
V = ["a", "b", "c", "d", "h", "t"]
def val(d=0):
    k = R.randrange(23)
    if k < 6 or d > 3: return R.choice(V)
    if k == 6: return str(R.choice([1, 2, 3, 7, 8, 15, 16, 31, 63, 64, 255, 256, 65535, 4294967295])) + "u"
    if k == 20: return "(%d - (u32)__builtin_clz((u32)%s | 1))" % (R.choice([31, 31, 30, 32, 63]), val(d + 1))
    if k == 21: return "(%d - (%s & %d))" % (R.choice([31, 63, 15, 255, 64]), val(d + 1), R.choice([15, 31, 63, 7]))
    if k == 22: return "((u64)%s >> ((%d - ((%s & 15) + %d)) & 63))" % (R.choice(V), R.choice([64, 32, 40]), R.choice(V), R.randrange(1, 9))
    if k == 7: return "(%s %s %d)" % (val(d + 1), R.choice(["<<", ">>"]), R.randrange(1, 31))
    if k == 8: return "(%s)(%s)" % (R.choice(U), val(d + 1))
    if k == 9: return "((%s << %d) * %s)" % (R.choice(["(u64)" + R.choice(V), R.choice(V)]), R.choice([1, 2, 3, 8, 16, 24, 31]), R.choice(["0xcf1bbcdcbbull", "2654435761u", "0x9e3779b185ebca87ull", "3u", "0x80000000u", "0x8000000000000000ull", "65536u", "1u"]))
    if k == 10: return "(((%s >> %d) << %d) & 0xffffffffu)" % (val(d + 1), R.randrange(1, 31), R.randrange(1, 12))
    if k == 11: x = R.choice(V); return "(%s & (%s - 1))" % (x, x)
    if k == 12: return "B[(%s) & 4095]" % val(d + 1)
    if k == 13: return "T[(%s) & 1023]" % val(d + 1)
    if k == 14: return "ror%d(%s, %s)" % (R.choice([8, 16, 32, 64]), val(d + 1), R.choice(V))
    if k == 15: return "(%s >> ((64 - (%s & 15) - (%s & 7)) & 63))" % ("(u64)" + R.choice(V), R.choice(V), R.choice(V))
    if k == 16: return "((u64)rd32(B + (%s & 4095)))" % val(d + 1)
    if k == 17: return "rd64(B + (%s & 4095))" % val(d + 1)
    return "(%s %s %s)" % (val(d + 1), R.choice(["+", "-", "*", "^", "|", "&"]), val(d + 1))
def stmt(ind):
    k = R.randrange(13); p = "    " * ind
    if k < 3: return p + "%s = %s;" % (R.choice(V[:5]), val())
    if k == 3: return p + "B[(%s) & 4095] = (u8)(%s%s);" % (val(2), val(1), R.choice(["", " & 255", " & 127", " & 0xfff"]))
    if k == 4: return p + "H[(%s) & 1023] = (u16)(%s%s);" % (val(2), val(1), R.choice(["", " & 65535", " & 0x1ffff", " & 255"]))
    if k == 5: return p + "T[(%s) & 1023] = (u32)(%s);" % (val(2), val(1))
    if k == 6: return p + "buf[nb++ & 15] = (u32)(%s);" % val(1)
    if k == 7:
        x = R.choice(["u64", "u32", "u16"]); o = R.choice(["> 0", "!= 0", ""])
        return p + "{ u32 lim = (u32)a & 15; for (%s m = (%s)(%s); m %s%s; m &= (m - 1)) { u32 z = (ctz(m) + (u32)b) & 31; %s buf[nb++ & 15] = T[z] + z; h += z; } }" % (x, x, val(1), o, R.choice([" && lim > 0", ""]) if o else "", R.choice(["if (z == 0) continue;", "if (T[z] < 5) break;", ""]))
    if k == 8: return p + "if ((%s)(%s) %s) %s = %s;" % (R.choice(U), val(1), R.choice(["> 0", "== 0", "<= 0", ">= 1", "< 9"]), R.choice(V[:5]), val(1))
    if k == 9:
        global LV
        LV += 1; v = "i%d" % LV
        return p + "for (u32 %s = 0; %s < %d; %s++) { t = %s; %s %s }" % (v, v, R.randrange(2, 20), v, v, stmt(ind + 1) if ind < 3 else "h++;", stmt(ind + 1) if ind < 3 else "c ^= t;")
    if k == 10: return p + "h = ((((rd64(B + (a & 4095)) << %d) * 0xcf1bbcdcbbull) ^ d) >> (64 - %s)) ; T[h >> 8 << 4 & 1023] = (u32)h & 255;" % (R.choice([8, 16, 24]), R.choice(["((u32)b %% 20 + 8)" % (), "18"]))
    if k == 11: return p + "{ u8* r = B + (((u32)h >> 8 << 4) & 4080); u32 p = (r[0] - 1) & 15; p += p == 0 ? 15 : 0; r[0] = (u8)p; r[p] = (u8)(h & 255); T[p * %s] = (u32)c; }" % R.choice(["1", "2", "4"])
    return p + "if (%s & 1) { %s = %s; } else { c += h; }" % (R.choice(V), R.choice(V[:5]), val(1))
for f in range(N):
    ty = [R.choice(U) for _ in range(4)]
    print("__attribute__((noinline)) static u64 f%d(%s a, %s b, %s c, %s d) {\n    u32 buf[16]; u32 nb = 0; u64 h = a; u32 t = 7; memset(buf, 0, sizeof buf);" % (f, *ty))
    for _ in range(R.randrange(4, 10)): print(stmt(1))
    print("    for (t = 0; t < 16; t++) h = h * 31 + buf[t];\n    return h + a * 3 + b * 5 + c * 7 + d + nb;\n}")
print("""int main(void) {
    for (int i = 0; i < 4200; i++) B[i] = (u8)rnd();
    for (int i = 0; i < 1100; i++) { H[i] = (u16)rnd(); T[i] = (u32)rnd(); } for (int i = 0; i < 600; i++) Q[i] = rnd();
    for (int r = 0; r < 12; r++) {
        u64 a = rnd(), b = rnd(), c = rnd(), d = rnd(); if (r % 3 == 1) { a &= 255; b &= 15; c &= 1; d = 0; } if (r % 4 == 2) { a = 0; c = ~0ull; }""")
for f in range(N): print('        printf("%d %%llx\\n", f%d(a, b, c, d));' % (f, f))
print("""        u64 s = 0; for (int i = 0; i < 4200; i++) s = s * 131 + B[i]; for (int i = 0; i < 1100; i++) s = s * 31 + H[i] + T[i];
        printf("%llx\\n", s);
    }
    return 0;
}""")
