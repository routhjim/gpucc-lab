// Straight-line code in vectors of 4 (gpu_block_vec.hpp) and look-alikes that must give the same values: volatile, overlapping pointers, goto into the block.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
typedef uint8_t px; typedef int16_t co;
#define BF(a,b,c,d,s0,s1,s2,s3) { int t0=(s0)+(s1),t1=(s0)-(s1),t2=(s2)+(s3),t3=(s2)-(s3); a=t0+t2; c=t0-t2; b=t1+t3; d=t1-t3; }
static __attribute__((noinline)) int satd(const px *a, int sa, const px *b, int sb) { int t[4][4], s = 0;
  for (int i = 0; i < 4; i++, a += sa, b += sb) BF(t[i][0],t[i][1],t[i][2],t[i][3],a[0]-b[0],a[1]-b[1],a[2]-b[2],a[3]-b[3])
  for (int i = 0; i < 4; i++) { int x,y,z,w; BF(x,y,z,w,t[0][i],t[1][i],t[2][i],t[3][i]) s += (x<0?-x:x)+(y<0?-y:y)+(z<0?-z:z)+(w<0?-w:w); } return s >> 1; }
#define DCT(NAME, TMP, OUT) static __attribute__((noinline)) void NAME(OUT *o, const px *a, int sa, const px *b, int sb) { TMP d[16], t[16]; \
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) d[y*4+x] = a[y*sa+x] - b[y*sb+x]; \
  for (int i = 0; i < 4; i++) { int p=d[i*4]+d[i*4+3],q=d[i*4+1]+d[i*4+2],r=d[i*4]-d[i*4+3],u=d[i*4+1]-d[i*4+2]; t[i]=p+q; t[4+i]=2*r+u; t[8+i]=p-q; t[12+i]=r-2*u; } \
  for (int i = 0; i < 4; i++) { int p=t[i*4]+t[i*4+3],q=t[i*4+1]+t[i*4+2],r=t[i*4]-t[i*4+3],u=t[i*4+1]-t[i*4+2]; o[i]=p+q; o[4+i]=2*r+u; o[8+i]=p-q; o[12+i]=r-2*u; } }
DCT(dct, co, co)
DCT(dct_vol, volatile co, co)
DCT(dct_volout, co, volatile co)
static __attribute__((noinline)) void step(int *o, const int *a) { int t[4]; t[0]=a[0]+a[3]; t[1]=a[1]+a[2]; t[2]=a[1]-a[2]; t[3]=a[0]-a[3]; o[0]=t[0]+t[1]; o[1]=t[3]+t[2]; o[2]=t[0]-t[1]; o[3]=t[3]-t[2]; }
static __attribute__((noinline)) void between(int *o, const int *a) { int t[4]; t[0]=a[0]+1; o[0]=t[0]; t[1]=a[1]+2; o[1]=t[1]; t[2]=a[2]+3; o[2]=t[2]; t[3]=a[3]+4; o[3]=t[3]; }
static __attribute__((noinline)) int into(int *o, const int *a, int k) { int t[4] = {9, 8, 7, 6}; if (k == 1) goto mid; if (k == 2) goto last;
  t[0]=a[0]-a[1]; t[1]=a[1]-a[2]; mid: t[2]=a[2]-a[3]; t[3]=a[3]-a[0]; last: o[0]=t[0]*3; o[1]=t[1]*3; o[2]=t[2]*3; o[3]=t[3]*3; return t[0]+t[3]; }
static __attribute__((noinline)) void wrap(uint32_t *o, const uint32_t *a) { uint32_t t[4]; for (int i = 0; i < 4; i++) t[i] = a[i] * 0x9e3779b9u + a[3-i]; for (int i = 0; i < 4; i++) o[i] = (t[i] << 7) ^ (t[3-i] >> 9); }
int main(void) { px a[256], b[256]; uint32_t h = 7; for (int i = 0; i < 256; i++) { h = h * 1103515245u + 12345u; a[i] = h >> 16; b[i] = h >> 23; }
  memset(a + 200, 255, 56); memset(b + 200, 0, 56); uint64_t s = 0; co o[16]; volatile co v[16];
  for (int k = 0; k < 220; k += 3) { int q = k > 180 ? 180 : k; s = s * 31 + satd(a+q, 16, b+q, 16) + satd(a+q, 3, b+q, 7); dct(o, a+q, 16, b+q, 16); for (int i = 0; i < 16; i++) s = s * 33 + (uint16_t)o[i];
    dct_vol(o, a+q, 5, b+q, 9); for (int i = 0; i < 16; i++) s = s * 33 + (uint16_t)o[i]; dct_volout(v, a+q, 16, b+q, 16); for (int i = 0; i < 16; i++) s = s * 33 + (uint16_t)v[i]; }
  printf("%llu %d\n", (unsigned long long)s, satd(a+200, 4, b+200, 4));
  for (int d = -4; d <= 4; d++) { int m[16]; for (int i = 0; i < 16; i++) m[i] = i * i - 20; step(m + 6 + d, m + 6); between(m + 6 - d, m + 6); for (int i = 0; i < 16; i++) printf("%d ", m[i]); puts(""); }
  for (int k = 0; k < 3; k++) { int m[4] = {5, -7, 2147483647, -2147483647}, r[4]; m[2] >>= 2; m[3] >>= 2; printf("%d ", into(r, m, k)); printf("%d %d %d %d\n", r[0], r[1], r[2], r[3]); }
  uint32_t w[4] = {1, 0xffffffffu, 77, 0x80000000u}; for (int i = 0; i < 5; i++) { wrap(w, w); printf("%u %u %u %u\n", w[0], w[1], w[2], w[3]); } return 0; }
