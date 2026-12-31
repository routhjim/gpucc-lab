// Read-modify-write on memory (`op [m],r` / `op [m],imm`) and look-alikes; output compared with a reference compiler.
#include <stdio.h>
#include <stdint.h>
typedef uint32_t u32; typedef uint64_t u64;
#define NI __attribute__((noinline))
#define OPS(T,n) \
NI void add_##n(T*p,long i,T v){p[i]+=v;} NI void sub_##n(T*p,long i,T v){p[i]-=v;} NI void and_##n(T*p,long i,T v){p[i]&=v;}\
NI void or_##n(T*p,long i,T v){p[i]|=v;} NI void xor_##n(T*p,long i,T v){p[i]^=v;}\
NI void addi_##n(T*p,long i){p[i+3]+=5;} NI void subi_##n(T*p,long i){p[i]-=1000;} NI void andi_##n(T*p,long i){p[i]&=~0xff0;}\
NI void ori_##n(T*p,long i){p[i]|=0x7f;} NI void xori_##n(T*p,long i){p[i]^=0x12345;} NI void inc_##n(T*p){(*p)++;} NI void dec_##n(T*p){--p[40];}
OPS(u32,w) OPS(u64,q)
/* look-alikes: value used again, flags used (folds, the zero flag is the same), volatile, another cell, reversed subtract, narrow */
NI u32 used(u32*p,int i){return p[i]+=7;} NI int flag(u32*p,int i){if((p[i]-=3)==0)return 1;return 2;}
NI void vol(volatile u32*p,int i){p[i]+=1;} NI void other(u32*p,int i){p[i+1]=p[i]+1;} NI void rsub(u32*p,int i,u32 v){p[i]=v-p[i];}
NI void self(u32*p,int i){p[i]+=p[i];} NI void idx(u32*p,int i){p[i]+=i;} NI void ptr(u64*p){*p+=(u64)(uintptr_t)p&0;*p+=(u64)3;}
NI void big(u64*p){*p+=0x123456789abULL;*p^=0x80000000ULL;*p&=0xffffffffULL;} NI void b8(uint8_t*p,int i){p[i]++;} NI void b16(uint16_t*p,int i){p[i]+=9;}
NI void trunc64(u32*p,u64 v){*p=(u32)(*p+v);} NI void alias(u32*p,u32*q){*p+=*q;*q+=*p;*p-=*q;}
NI void hist(u32*h,const uint8_t*d,int n){for(int i=0;i<n;i++)h[d[i]]++;} struct s{int a;u32 c[8];u64 z;}; NI void fld(struct s*x,int k){x->c[k&7]+=2;x->z|=1ull<<k;x->a^=k;}
static u32 w[64];static u64 q[64];static uint8_t b[64];static uint16_t h[64];
#define RUN(n,a) add_##n(a,1,77);sub_##n(a,2,99);and_##n(a,3,0xf0f0f);or_##n(a,4,0x101);xor_##n(a,5,0xffff);addi_##n(a,6);subi_##n(a,7);andi_##n(a,8);ori_##n(a,10);xori_##n(a,11);inc_##n(a+12);dec_##n(a+2);
int main(){for(int i=0;i<64;i++){w[i]=i*2654435761u;q[i]=i*0x9e3779b97f4a7c15ull;b[i]=(i*37)&63;h[i]=i*3333;}
 struct s x={3,{1,2,3},4};for(int r=0;r<9;r++){RUN(w,w) RUN(q,q) w[50]=used(w,20);w[51]=flag(w,21);w[22]=3;w[52]=flag(w,22);vol(w,23);other(w,24);rsub(w,26,5);self(w,27);idx(w,28);ptr(q+30);big(q+31);b8(b,3);b[3]&=63;b16(h,4);trunc64(w+29,0xfffffffff7ull);alias(w+30,w+30);alias(w+31,w+32);hist(w,b,64);fld(&x,r+30);}
 u64 s=0;for(int i=0;i<64;i++){s=s*31+w[i]+q[i]*3+b[i]+h[i];printf("%d %u %llu\n",i,w[i],(unsigned long long)q[i]);}for(int i=0;i<8;i++)s=s*31+x.c[i];printf("%llu %d %llu\n",(unsigned long long)s,x.a,(unsigned long long)x.z);}
