/* _Float16: the output must be that of gcc; PART 1 and 2 are the halves of a program of two objects. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#ifndef PART
#define PART 3
#endif
typedef _Float16 h;
struct S { h a; h b[3]; float f; }; struct T { h x, y; }; union U { h v; unsigned short u; };
h add(h a, h b); h many(int i, h a, double d, h b, float c, h e, h f, h g, h j, h k, h l, h m); struct T st(struct T t, h s); struct S ss(struct S s); double va(int n, ...); float tof(h x); int cmp(h a, h b);
#define G(x) _Generic((x), _Float16: 16, float: 32, double: 64, long double: 80, int: 1)
#if PART & 1
h add(h a, h b) { return a + b; }
h many(int i, h a, double d, h b, float c, h e, h f, h g, h j, h k, h l, h m) { return i + a * 2 - b + c * e - f + g * j - k + l / m + (h)d; }
struct T st(struct T t, h s) { struct T r = { t.y * s, t.x + s }; return r; }
struct S ss(struct S s) { s.b[1] = s.a * 3; s.f += s.b[2]; s.a++; return s; }
double va(int n, ...) { va_list a; va_start(a, n); double s = 0; while (n--) { s = s * 2 + va_arg(a, _Float16); s += va_arg(a, int); } va_end(a); return s; }
float tof(h x) { return x; }
int cmp(h a, h b) { return (a < b) + 2 * (a <= b) + 4 * (a > b) + 8 * (a >= b) + 16 * (a == b) + 32 * (a != b); }
#endif
#if PART & 2
static h g1 = 0.1f16, g2 = 1.0 / 3, g3 = 7, g4 = 65520.0, g5 = -1e-7, ga[20] = { 1, 2.5, -3.25f, 0.1, 1e5, [10] = 1.0f16 / 3, -4 }, gz; static const h gc[] = { 0.1f, 0.2f, 0.3f }; static float gf = (h)0.1; static double gd = (double)(h)(1.0 / 3); static struct S gs = { 1.5, { 2.5, 0.3 }, 1.1f };
static unsigned bits(h x) { union U u; u.v = x; return u.u; }
static inline h inl(h a, h b) { return a * b; }
int main(void) {
    unsigned sum = 0, bad = 0; volatile h v;
    for (unsigned i = 0; i < 65536; i++) { union U u; u.u = i; float f = u.v; unsigned x; if (f != f) { if (bits(u.v) == 0) bad++; continue; } memcpy(&x, &f, 4); sum = sum * 31 + x; v = f; if (bits(v) != i) bad++; }
    printf("%x %u\n", sum, bad); sum = 0;
    unsigned r = 12345; for (int i = 0; i < 400000; i++) { r = r * 1664525 + 1013904223; unsigned x = r; if (i & 1) x = (x & 0x80ffffffu) | ((0x30 + r % 27) << 23 & 0x7f000000); if (i % 7 == 0) x &= ~0xfffu; float f; memcpy(&f, &x, 4); if (f != f) continue; volatile float vf = f; h a = vf; sum = sum * 31 + bits(a); double d = (double)vf * (1 + (i % 5 - 2) * 1e-12); volatile double vd = d; h b = vd; sum = sum * 31 + bits(b); }
    printf("%x\n", sum); volatile long double ld = 1.00048828125000000001L; volatile double d1 = 1.00048828125; h hl = ld, hd = d1; printf("%x %x\n", bits(hl), bits(hd));
    h a[] = { 1.0009765625f16, 3, -0.5, 60000, 6e-8, 0 }, *p = a;
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { h s = a[i] + a[j], m = a[i] * a[j], q = a[i] / (j == 5 ? 1 : a[j]), d = a[i] - a[j]; float ex = a[i] * a[j] + a[j]; printf("%x %x %x %x %a %d ", bits(s), bits(m), bits(q), bits(d), ex, cmp(a[i], a[j])); } printf("\n");
    printf("%x %x %x %x %x %x %a %a\n", bits(g1), bits(g2), bits(g3), bits(g4), bits(g5), bits(gz), gf, gd); for (int i = 0; i < 20; i++) printf("%x ", bits(ga[i])); for (int i = 0; i < 3; i++) printf("%x ", bits(gc[i])); printf("%x %x %x %x %a\n", bits(gs.a), bits(gs.b[0]), bits(gs.b[1]), bits(gs.b[2]), gs.f);
    printf("%d %d %d %d %d %zu %zu %zu\n", G(a[0]), G(a[0] + a[1]), G(a[0] + 1), G(a[0] + 1.0f), G(1.0f16), sizeof(a[0] * a[1]), sizeof(struct S), _Alignof(h));
    printf("%x %x ", bits(add(a[0], a[1])), bits(many(1, a[0], 2.5, a[1], 1.5f, a[2], 1, 2, 3, 4, 5, 6))); struct T t = st((struct T){ 1.5, 2.5 }, 3); printf("%x %x ", bits(t.x), bits(t.y)); struct S s = ss(gs); printf("%x %x %a\n", bits(s.a), bits(s.b[1]), s.f);
    printf("%g %a %x\n", va(3, a[0], 1, a[1], 2, a[0] * a[0], 3), tof(a[0] * a[0]), bits(inl(a[0], a[0]))); volatile int i7 = 70000; volatile unsigned long ul = 1ul << 63; printf("%a %a %x %x\n", (float)(a[1] * i7), (float)(a[0] + ul), bits(i7), bits((h)2049));
    h x = a[0]; float fa = x * x, fb = (h)(x * x), fc = (x = x * x); printf("%a %a %a\n", fa, fb, fc); x++; printf("%x ", bits(x)); h old = x--; printf("%x %x ", bits(old), bits(x)); --x; x += 2.5; x *= 1.1; x /= 3; x -= 1; printf("%x %x %x\n", bits(x), bits(-x), bits(+x));
    printf("%d %d %u %ld %lu %d\n", (int)a[3], (int)a[2], (unsigned)a[3], (long)-a[3], (unsigned long)a[3], (_Bool)a[4]); printf("%d %d %d\n", !a[5], a[4] ? 1 : 0, a[5] || a[1]); if (a[5]) printf("no\n"); while (a[1] > 0) a[1]--; printf("%x\n", bits(a[1])); *p++ = 2.5; printf("%x %x\n", bits(a[0]), bits(*p)); h sum2 = 0; for (int i = 0; i < 100; i++) sum2 += 0.1f16; printf("%x\n", bits(sum2));
    h c = a[2] > 0 ? a[2] : a[0]; printf("%x %Lg\n", bits(c), (long double)a[2] * 3); __int128 w = a[3]; printf("%d %x\n", (int)w, bits((h)w)); printf("%d %s\n", __FLT16_MANT_DIG__, __FLT16_MAX__ == 65504 ? "max" : "?"); return 0;
}
#endif
