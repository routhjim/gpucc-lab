/* Bit-fields under #pragma pack(1/2/4/8) and packed: contiguous placement, zero-width fields,
   alignment of structs with unnamed bit-fields. Bytes must equal gcc's. */
#include <stdio.h>
#include <string.h>
#define DUMP(name, obj) do { unsigned char raw[sizeof(obj)]; memcpy(raw, &(obj), sizeof(obj)); \
    printf("%s %d:", name, (int)sizeof(obj)); for (unsigned i = 0; i < sizeof(obj); i++) printf(" %02x", raw[i]); printf("\n"); } while (0)
struct __attribute__((packed)) a1 { char c; int i; } a1;
struct a2 { char c; int i; } __attribute__((packed)) a2;
struct __attribute__((packed)) a3 { char c; unsigned i : 12; unsigned j : 12; } a3;
struct a4 { char c; unsigned i : 12; unsigned j : 12; } __attribute__((packed)) a4;
struct a5 { char c; unsigned i : 12 __attribute__((packed)); unsigned j : 12; } a5;
#pragma pack(2)
struct b2 { unsigned a : 20; unsigned b : 20; unsigned short c : 10; unsigned short d : 10; char e; unsigned : 0; char f; } b2;
struct b2z { char e; unsigned short : 0; char f; long long : 0; char g; } b2z;
#pragma pack()
#pragma pack(4)
struct b4 { unsigned a : 20; unsigned b : 20; unsigned short c : 10; unsigned short d : 10; char e; unsigned : 0; char f; long long g : 40; long long h : 40; } b4;
#pragma pack()
#pragma pack(8)
struct b8 { unsigned a : 20; unsigned b : 20; unsigned short c : 10; unsigned short d : 10; char e; unsigned : 0; char f; } b8;
#pragma pack()
#pragma pack(1)
struct b1z { char e; unsigned short : 0; char f; long long : 0; char g; char : 0; char h; } b1z;
#pragma pack()
struct __attribute__((packed)) kz { char e; unsigned : 0; char f; short s : 3; short : 0; char g; } kz;
int main(void) {
    a1.c = 1; a1.i = 0x22334455; DUMP("a1", a1); a2.c = 1; a2.i = 0x22334455; DUMP("a2", a2);
    a3.c = 1; a3.i = 0xabc; a3.j = 0x123; DUMP("a3", a3); a4.c = 1; a4.i = 0xabc; a4.j = 0x123; DUMP("a4", a4);
    a5.c = 1; a5.i = 0xabc; a5.j = 0x123; DUMP("a5", a5);
    b2.a = 0xfffff; b2.b = 0xaaaaa; b2.c = 0x3ff; b2.d = 0x155; b2.e = 0x11; b2.f = 0x22; DUMP("b2", b2);
    b2z.e = 1; b2z.f = 2; b2z.g = 3; DUMP("b2z", b2z);
    b4.a = 0xfffff; b4.b = 0xaaaaa; b4.c = 0x3ff; b4.d = 0x155; b4.e = 0x11; b4.f = 0x22; b4.g = 0x1234567890LL; b4.h = 0x0fedcba987LL; DUMP("b4", b4);
    b8.a = 0xfffff; b8.b = 0xaaaaa; b8.c = 0x3ff; b8.d = 0x155; b8.e = 0x11; b8.f = 0x22; DUMP("b8", b8);
    b1z.e = 1; b1z.f = 2; b1z.g = 3; b1z.h = 4; DUMP("b1z", b1z);
    kz.e = 1; kz.f = 2; kz.s = 3; kz.g = 4; DUMP("kz", kz);
    return 0;
}
