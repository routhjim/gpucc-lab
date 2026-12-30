/* Bit-field layout under #pragma pack and __attribute__((packed)): the bytes of each object after
   every field was written must be the same as with gcc, and so must sizes and values read back. */
#include <stdio.h>
#include <string.h>
#define DUMP(name, obj) do { unsigned char raw[sizeof(obj)]; memcpy(raw, &(obj), sizeof(obj)); \
    printf("%s %d:", name, (int)sizeof(obj)); for (unsigned i = 0; i < sizeof(obj); i++) printf(" %02x", raw[i]); printf("\n"); } while (0)
#pragma pack(1)
struct s { int : 28; unsigned : 17; unsigned a : 25; } b;
struct p1a { unsigned char c; unsigned f : 20; unsigned g : 12; unsigned char d; } p1a;
struct p1b { unsigned char a : 5; unsigned char b : 5; unsigned short c : 11; unsigned short d : 6; } p1b;
struct p1c { char c; long long w : 40; long long x : 30; int y : 7; } p1c;
struct p1d { unsigned a : 3; unsigned : 0; unsigned b : 5; char c; unsigned d : 31; } p1d;
#pragma pack()
#pragma pack(2)
struct p2a { char c; unsigned f : 20; unsigned g : 13; char d; unsigned long long h : 50; } p2a;
struct p2b { unsigned short a : 9; unsigned b : 9; unsigned c : 15; } p2b;
#pragma pack()
#pragma pack(push, 4)
struct p4a { char c; unsigned long long f : 33; unsigned long long g : 33; int h : 5; } p4a;
#pragma pack(pop)
struct t { unsigned x : 3; unsigned : 0; unsigned y : 5; } u = { 5, 9 };
struct n1 { char c; int a : 7; int b2 : 26; short s : 9; long long w : 40; unsigned z : 1; } n1;
struct __attribute__((packed)) k1 { unsigned char a : 4, b : 4; unsigned short c : 12, d : 4; unsigned e : 24; unsigned f : 8; } k1;
struct __attribute__((packed)) k2 { char c; unsigned a : 12; unsigned b2 : 12; unsigned d : 8; char e; } k2;
struct __attribute__((packed)) k3 { unsigned a : 3; unsigned b2 : 13; int c : 16; char d; long long e : 24; } k3;
static struct p1a ip1 = { 0x5a, 0xabcde, 0x123, 0x77 };
static struct k2 ik2 = { 'q', 0x123, 0xfed, 0x99, 'z' };
int main(void) {
    b.a = 2097152; printf("%u %d %u %u %d\n", b.a, (int)sizeof(b), u.x, u.y, (int)sizeof(u));
    p1a.c = 0x11; p1a.f = 0xfedcb; p1a.g = 0xa5a; p1a.d = 0x22; DUMP("p1a", p1a); printf("%x %x\n", p1a.f, p1a.g);
    p1b.a = 21; p1b.b = 10; p1b.c = 0x555; p1b.d = 0x2a; DUMP("p1b", p1b); printf("%d %d %x %x\n", p1b.a, p1b.b, p1b.c, p1b.d);
    p1c.c = 1; p1c.w = -123456789012LL; p1c.x = 0x12345678; p1c.y = -9; DUMP("p1c", p1c); printf("%lld %lld %d\n", (long long)p1c.w, (long long)p1c.x, p1c.y);
    p1d.a = 5; p1d.b = 19; p1d.c = 3; p1d.d = 0x7654321f; DUMP("p1d", p1d); printf("%u %u %x\n", p1d.a, p1d.b, p1d.d);
    p2a.c = 1; p2a.f = 0xabcde; p2a.g = 0x1234; p2a.d = 2; p2a.h = 0x2aaaa55555555ULL; DUMP("p2a", p2a); printf("%x %x %llx\n", p2a.f, p2a.g, (unsigned long long)p2a.h);
    p2b.a = 0x1ff; p2b.b = 0x155; p2b.c = 0x7abc; DUMP("p2b", p2b); printf("%x %x %x\n", p2b.a, p2b.b, p2b.c);
    p4a.c = 7; p4a.f = 0x1deadbeefULL; p4a.g = 0x0cafef00dULL; p4a.h = -3; DUMP("p4a", p4a); printf("%llx %llx %d\n", (unsigned long long)p4a.f, (unsigned long long)p4a.g, p4a.h);
    n1.c = 1; n1.a = -5; n1.b2 = 0x1234567; n1.s = -100; n1.w = 0x7fffffffffLL; n1.z = 1; DUMP("n1", n1); printf("%d %x %d %llx %u\n", n1.a, n1.b2, n1.s, (long long)n1.w, n1.z);
    k1.a = 9; k1.b = 6; k1.c = 0xabc; k1.d = 5; k1.e = 0x123456; k1.f = 0x78; DUMP("k1", k1); printf("%x %x %x %x %x %x\n", k1.a, k1.b, k1.c, k1.d, k1.e, k1.f);
    k2.c = 'c'; k2.a = 0xabc; k2.b2 = 0x123; k2.d = 0xee; k2.e = 'e'; DUMP("k2", k2); printf("%x %x %x\n", k2.a, k2.b2, k2.d);
    k3.a = 5; k3.b2 = 0x1abc; k3.c = -2; k3.d = 4; k3.e = -70000; DUMP("k3", k3); printf("%u %x %d %lld\n", k3.a, k3.b2, k3.c, (long long)k3.e);
    DUMP("ip1", ip1); DUMP("ik2", ik2); printf("%x %x %x %x\n", ip1.f, ip1.g, ik2.a, ik2.b2);
    p1a.f++; p1a.g += 3; k2.b2 ^= 0xfff; p2a.h -= 1; printf("%x %x %x %llx\n", p1a.f, p1a.g, k2.b2, (unsigned long long)p2a.h);
    return 0;
}
