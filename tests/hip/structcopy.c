#include <stdio.h>
#include <string.h>
typedef struct { long a; int b; char c[3]; } S19;   /* 24 with padding */
typedef struct { char x[13]; } S13;
typedef struct { double d[8]; } S64;
typedef struct { int v[40]; } S160;
S19 g19; S13 g13; S64 g64; S160 g160;
void cp(S19* a, S13* b, S64* c, S160* d){ g19 = *a; g13 = *b; g64 = *c; g160 = *d; *a = g19; }
S13 ret13(S13* p){ S13 t = *p; t.x[0]++; return t; }
int main(void){ S19 a={1,2,{3,4,5}}; S13 b; S64 c; S160 d; for(int i=0;i<13;i++) b.x[i]=(char)(i*7); for(int i=0;i<8;i++) c.d[i]=i*1.5; for(int i=0;i<40;i++) d.v[i]=i*i;
  cp(&a,&b,&c,&d); S13 r = ret13(&b); long h=g19.a+g19.b+g19.c[2]; for(int i=0;i<13;i++) h=h*31+g13.x[i]+r.x[i]; for(int i=0;i<8;i++) h=h*31+(long)g64.d[i]; for(int i=0;i<40;i++) h=h*31+g160.v[i]; printf("%ld\n",h); return 0; }
