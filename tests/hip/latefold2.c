// Late folding, part two (src/gpu_ir_latefold2.cuh, docs/latefold.md): shifts in the base of an address, masks of values that are narrow already, x & (x - 1),
// x > 0u, a shift in front of a multiplication, copies of an address that a load overwrites, rotates by a variable count; and forms that only look like them.
#include <stdio.h>
#define N __attribute__((noinline))
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned u32; typedef unsigned long long u64;
N u16 a16(u16 v,u32 c){ c&=15; return (u16)((v>>c)|(u16)(v<<((0u-c)&15))); }
N u32 r32(u32 v,u32 c){ return (v>>c)|(v<<((-c)&31)); }
N u32 l32(u32 v,u32 c){ return (v<<c)|(v>>(32-c)); }
N u64 l64(u64 v,int c){ return (v<<c)|(v>>(64-c)); }
N u32 bad1(u32 v,u32 c){ return (v<<c)|(v>>(31-c)); }
N u32 bad2(u32 v,u32 w,u32 c){ return (v<<c)|(w>>(32-c)); }
N u32 bad3(u32 v,u32 c){ return (v<<c)+(v>>((32-c)&31)); }
N u16 bad4(u16 v,u32 c){ return (u16)((v>>c)|(u16)(v<<((0u-c)&15))); }
N u32 pcg(u64 s){ u32 x=(u32)(((s>>18u)^s)>>27u); u32 r=(u32)(s>>59u); return (x>>r)|(x<<((-r)&31)); }
N u64 keep(u64 v,u32 c,u32*p){ u32 m=(64-c)&63; *p=m; return (v<<c)|(v>>m); }
N u32 both(u32 v,u32 c){ c&=31; u32 m=-c; u32 r=(v>>c)|(v<<(m&31)); return r+m*3+c; }
N u32 neg2(u32 v,u32 c){ c=-c; return (v>>(c&31))|(v<<((-c)&31)); }
N u32 bad5(u32 v,u32 c){ u32 d=c; c=-c; return ((v>>(c&31))|(v<<(d&31)))+c; }
N u32 bad6(u32 v,u32 c){ u32 a=v>>(c&31); c=-c; return a|(v<<(c&31)); }
N u32 bad7(u32 v,u32 c){ u32 a=v>>(c&31); c=-c; return a|(v>>(c&31)); }
N u32 bad8(u32 v,u32 c){ c=-c; u32 a=v>>(c&31); return a|(v<<(c&31)); }
u32 T[1024]; u8 B[4096]; u64 Q[64];
N u32 swapst(u64 i,u32 v){ T[(i>>3)&1023]=v; T[(i>>5)&1023]+=v; Q[i&63]=v; return T[i&1023]; }
N u32 mask1(u64 h,u32 v){ u64 r=(u32)h>>8<<4; B[r&4095]=(u8)(v&255); B[(r+1)&4095]=(u8)(v&127); return (u32)r; }     // the second mask stays
N u64 cut1(u64 h){ return (u32)(h>>40<<4)+(u64)(u32)(h>>36<<8)+(u64)(u32)(h>>8<<4); }
N u32 bits(u64 m){ u32 n=0; for(;m>0;m&=m-1) n=n*3+(u32)__builtin_ctzll(m); return n; }
N u32 bits32(u32 m,u32 k){ u32 n=0; while(m){ n+=k; m=m&(m-1); } return n+(m<=0); }
N u32 near1(u64 m){ return (u32)((m&(m-2))+(m&(m+1))+(m|(m-1))); }
N u32 carry(u64 m){ u64 r=m&(m-1); return (r==0)+2*((long long)r<0)+4*(r<=0)+8*(r>0); }
N u64 hash(const u8*p,u32 b){ u64 v; __builtin_memcpy(&v,p,8); return ((v<<24)*889523592379ull)>>(64-b); }
N u64 hash2(u64 v){ return (v<<60)*16ull+(v<<3)*5+(v<<2)*(1ull<<62)+(u32)((u32)v<<7)*(u64)3+((u32)v<<31)*6u; }
N u32 load(u8*p,u64 i,u8**q){ u8*a=p+(i&2047)*2; *q=a; u32 v=a[0]; return v+a[1]; }
N u64 ksub(u32 n,u64 v){ return (v>>(64-(n+8)))+(v<<(70-(n+6))); }
N u32 high(u32 x){ return (31-(u32)__builtin_clz(x))*256+(63-(u32)__builtin_clzll(x)); }
N u32 near2(u32 x){ return (30-(u32)__builtin_clz(x))+(31-(x&63))+(63-(x&31)); }
int main(void){ u64 x=0x123456789abcdef1ull; u8*qq; for(u32 i=0;i<4096;i++)B[i]=(u8)(i*37>>3); u32 s=0; for(int i=0;i<4000;i++){ x^=x<<13;x^=x>>7;x^=x<<17; u32 c=(u32)(x>>40)&31, c1=c?c:1, q; u64 v=x*0x9e3779b97f4a7c15ull;
 s=s*31+a16((u16)v,c)+r32((u32)v,c)*3; s=s*31+l32((u32)v,c1)+(u32)l64(v,(int)c1); s=s*31+(u32)(l64(v,c1+20)>>32)+bad1((u32)v,c&15)+bad2((u32)v,(u32)x,c1); s=s*31+bad3((u32)v,c&31)+bad4((u16)v,c&15)+pcg(v); s=s*31+(u32)keep(v,c1,&q)+q+both((u32)v,c)+neg2((u32)v,(u32)(x>>33)); s=s*31+bad5((u32)v,c)+bad6((u32)v,c)+bad7((u32)v,c)+bad8((u32)v,(u32)(x>>35)); s=s*31+swapst(v,c)+mask1(v,(u32)x); s=s*31+(u32)cut1(v)+bits(v&x)+bits(0)+bits32((u32)v,c)+bits32(0,1); s=s*31+near1(v)+carry(v)+carry(1ull<<c)+carry(3ull<<62)+carry(0);
 s=s*31+(u32)hash(B+(v&2047),8+c%24)+(u32)(hash2(v)>>7)+load(B,x,&qq)+*qq; s=s*31+(u32)ksub(1+c,v)+high((u32)v|1)+high(c1)+near2((u32)v|1); if(i%400==0)printf("%x\n",s);}
 for(u32 i=0;i<1024;i++)s=s*31+T[i]; for(u32 i=0;i<4096;i++)s=s*31+B[i]; printf("%x\n",s);return 0;}
