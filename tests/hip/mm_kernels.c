/* Ten small loops of intrinsics, for speed and for equal results: mm_kernels [a-j] [rounds]. Without arguments all of them, 3 rounds. docs/intrinsics.md */
#include <smmintrin.h>
#include <wmmintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define NI __attribute__((noinline))
NI int ksum(const int *p, long n){ __m128i s=_mm_setzero_si128(); for(long i=0;i<n;i+=4) s=_mm_add_epi32(s,_mm_loadu_si128((const __m128i*)(p+i)));
 s=_mm_add_epi32(s,_mm_srli_si128(s,8)); s=_mm_add_epi32(s,_mm_srli_si128(s,4)); return _mm_cvtsi128_si32(s);}
NI long kmemchr(const unsigned char *p, int c, long n){ __m128i v=_mm_set1_epi8((char)c); for(long i=0;i<n;i+=16){ int m=_mm_movemask_epi8(_mm_cmpeq_epi8(v,_mm_loadu_si128((const __m128i*)(p+i)))); if(m) return i+__builtin_ctz(m);} return -1;}
NI size_t kstrlen(const char *s){ const __m128i z=_mm_setzero_si128(); const char*p=s; for(;;){ __m128i a=_mm_load_si128((const __m128i*)p); unsigned m=_mm_movemask_epi8(_mm_cmpeq_epi8(a,z)); if(m) return p-s+__builtin_ctz(m); p+=16; } }
NI void ksaxpy(float *y,const float *x,float a,long n){ __m128 va=_mm_set1_ps(a); for(long i=0;i<n;i+=4) _mm_storeu_ps(y+i,_mm_add_ps(_mm_loadu_ps(y+i),_mm_mul_ps(va,_mm_loadu_ps(x+i)))); }
NI void kunpack(uint8_t *d,const uint8_t *a,const uint8_t *b,long n){ const __m128i sh=_mm_setr_epi8(1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14); for(long i=0;i<n;i+=16){ __m128i x=_mm_loadu_si128((const __m128i*)(a+i)),y=_mm_loadu_si128((const __m128i*)(b+i)); __m128i l=_mm_unpacklo_epi8(x,y),h=_mm_unpackhi_epi8(x,y); _mm_storeu_si128((__m128i*)(d+2*i),_mm_shuffle_epi8(l,sh)); _mm_storeu_si128((__m128i*)(d+2*i+16),_mm_shuffle_epi8(h,sh)); } }
static inline __m128i rotl(__m128i x,int r){ return _mm_or_si128(_mm_sll_epi32(x,_mm_cvtsi32_si128(r)),_mm_srl_epi32(x,_mm_cvtsi32_si128(32-r))); }
#define ROTL(x,r) _mm_or_si128(_mm_slli_epi32(x,r),_mm_srli_epi32(x,32-(r)))
NI uint32_t khash(const uint8_t *p,long n){ const __m128i p1=_mm_set1_epi32((int)2654435761u),p2=_mm_set1_epi32((int)2246822519u); __m128i v=_mm_set_epi32(1,2,3,4);
 for(long i=0;i<n;i+=16){ __m128i k=_mm_loadu_si128((const __m128i*)(p+i)); v=_mm_add_epi32(v,_mm_mullo_epi32(k,p2)); v=ROTL(v,13); v=_mm_mullo_epi32(v,p1);} 
 uint32_t t[4]; _mm_storeu_si128((__m128i*)t,v); return t[0]+t[1]*3+t[2]*5+t[3]*7; }
NI void kaes(uint8_t *d,const uint8_t *s,const __m128i *rk,long n){ for(long i=0;i<n;i+=16){ __m128i b=_mm_loadu_si128((const __m128i*)(s+i)); b=_mm_xor_si128(b,rk[0]); for(int r=1;r<10;r++) b=_mm_aesenc_si128(b,rk[r]); b=_mm_aesenclast_si128(b,rk[10]); _mm_storeu_si128((__m128i*)(d+i),b);} }
NI uint64_t kcrc(const uint8_t *p,long n){ const __m128i k=_mm_set_epi64x(0x1751997d0,0x0ccaa009e); __m128i x=_mm_loadu_si128((const __m128i*)p); for(long i=16;i<n;i+=16){ __m128i a=_mm_clmulepi64_si128(x,k,0x00),b=_mm_clmulepi64_si128(x,k,0x11); x=_mm_xor_si128(_mm_xor_si128(a,b),_mm_loadu_si128((const __m128i*)(p+i))); } return (uint64_t)_mm_cvtsi128_si64(x)^(uint64_t)_mm_extract_epi64(x,1); }
NI double kdot(const double *a,const double *b,long n){ __m128d s=_mm_setzero_pd(),t=s; for(long i=0;i<n;i+=4){ s=_mm_add_pd(s,_mm_mul_pd(_mm_loadu_pd(a+i),_mm_loadu_pd(b+i))); t=_mm_add_pd(t,_mm_mul_pd(_mm_loadu_pd(a+i+2),_mm_loadu_pd(b+i+2))); } s=_mm_add_pd(s,t); return _mm_cvtsd_f64(_mm_add_sd(s,_mm_unpackhi_pd(s,s))); }
NI void kchacha(uint32_t *st,long n){ __m128i a=_mm_loadu_si128((__m128i*)st),b=_mm_loadu_si128((__m128i*)(st+4)),c=_mm_loadu_si128((__m128i*)(st+8)),d=_mm_loadu_si128((__m128i*)(st+12));
 for(long i=0;i<n;i++){ a=_mm_add_epi32(a,b); d=_mm_xor_si128(d,a); d=ROTL(d,16); c=_mm_add_epi32(c,d); b=_mm_xor_si128(b,c); b=ROTL(b,12); a=_mm_add_epi32(a,b); d=_mm_xor_si128(d,a); d=ROTL(d,8); c=_mm_add_epi32(c,d); b=_mm_xor_si128(b,c); b=ROTL(b,7);
  b=_mm_shuffle_epi32(b,0x39); c=_mm_shuffle_epi32(c,0x4e); d=_mm_shuffle_epi32(d,0x93); }
 _mm_storeu_si128((__m128i*)st,a);_mm_storeu_si128((__m128i*)(st+4),b);_mm_storeu_si128((__m128i*)(st+8),c);_mm_storeu_si128((__m128i*)(st+12),d); }
static uint8_t A[65536+64] __attribute__((aligned(64))),B[65536+64] __attribute__((aligned(64))),D[2*65536+64] __attribute__((aligned(64)));
static float X[16384],Y[16384]; static double DA[8192],DB[8192];
int main(int c,char**v){ int w=c>1?v[1][0]-'a':-1, R=c>2?atoi(v[2]):3; uint32_t x=7; for(int i=0;i<65536;i++){ x=x*1103515245+12345; A[i]=(x>>16)|1; x=x*1103515245+12345; B[i]=x>>16; } for(int i=0;i<16384;i++){X[i]=(A[i]%64)/8.0f;Y[i]=i%9;} for(int i=0;i<8192;i++){DA[i]=A[i]/4.0;DB[i]=B[i]/8.0;}
 __m128i rk[11]; for(int i=0;i<11;i++) rk[i]=_mm_loadu_si128((__m128i*)(B+16*i)); uint64_t h=0; uint32_t st[16]; for(int i=0;i<16;i++) st[i]=i*77777;
 for(int r=0;r<R;r++){
  if(w<0||w==0) h=h*31+(uint32_t)ksum((int*)A,16384);
  if(w<0||w==1) h=h*31+kmemchr(A,0,65536)+kmemchr(A,A[40000+r%100],65536);
  if(w<0||w==2) h=h*31+kstrlen((char*)A);
  if(w<0||w==3) { ksaxpy(Y,X,r&1?0.5f:-0.5f,16384); h=h*31+(int)Y[77]; }
  if(w<0||w==4) { kunpack(D,A,B,65536); h=h*31+D[999+r%100]; }
  if(w<0||w==5) h=h*31+khash(A,65536);
  if(w<0||w==6) { kaes(D,A,rk,65536); h=h*31+D[999+r%100]; }
  if(w<0||w==7) h=h*31+kcrc(A,65536);
  if(w<0||w==8) h=h*31+(uint64_t)kdot(DA,DB,8192);
  if(w<0||w==9) { kchacha(st,1000); h=h*31+st[3]; }
  A[r&1023]^=2; }
 printf("%016llx\n",(unsigned long long)h); return 0; }
