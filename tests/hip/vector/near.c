#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define N 200
static int A[N+80+200]; static float F[N+80+200]; static unsigned char C[N+80]; static short S[N+80]; static double D[N+80];
#define NI __attribute__((noinline))
NI void del(int*a,int n){for(int i=0;i<n;i++)a[i]=a[i+1];}
NI void ahead(int*a,int*b,int n){for(int i=0;i<n;i++)a[i]=b[i]+3;}
NI void aheadm(int*a,int m,int n){for(int i=0;i<n;i++)a[i]=a[i+m]*2;}
NI void two(int*a,int*b,int*c,int n){for(int i=0;i<n;i++){a[i]=c[i]+1;b[i]=a[i]^c[i+1];}}
NI void after(int*a,int*b,int*c,int n){for(int i=0;i<n;i++){a[i]=c[i]+1;c[i]=b[i]*3;}}
NI void after1(int*a,int*c,int n){for(int i=1;i<n;i++){a[i]=c[i]+1;c[i]=a[i-1]*3;}}
NI void mixed(int*a,int*c,int n){for(int i=1;i<n;i++){c[i]=a[i+1]*5;a[i]=c[i]+1;c[i]+=a[i-1]*3;}}
NI void anti2(int*a,int*b,int n){for(int i=0;i<n;i++){b[i]=a[i+1]*5;a[i]=b[i]+1;}}
NI void wrong(int*a,int*b,int n){for(int i=0;i<n;i++){a[i]=b[i]+1;b[i]=a[i+2]*3;}}
NI void stst(int*a,int*b,int n){for(int i=0;i<n;i++){a[i]=i;b[i]=-i;}}
NI void stst1(int*a,int n){for(int i=1;i<n;i++){a[i]=i;a[i-1]=-i;}}
NI void stst2(int*a,int n){for(int i=1;i<n;i++){a[i-1]=i;a[i]=-i;}}
NI void fl(float*a,float*b,float*c,int n){for(int i=0;i<n;i++)a[i]=b[i]*1.5f+c[i];}
NI void dl(double*a,double*b,double*c,int n){for(int i=0;i<n;i++){a[i]=b[i]*1.5;c[i]-=a[i];}}
NI void by(unsigned char*a,unsigned char*b,int n){for(int i=0;i<n;i++)a[i]=b[i];}
NI void by2(unsigned char*a,unsigned char*b,int n){for(int i=0;i<n;i++)a[i]=(b[i]+a[i]+1)>>1;}
NI void sh(short*a,short*b,int n){for(int i=0;i<n;i++)a[i]=b[i]+7;}
NI void shc(short*a,short*b,int n){for(int i=0;i<n;i++)a[i]=(short)(b[i]*3+a[i]);}
NI void bydel(unsigned char*a,int n){for(int i=0;i<n;i++)a[i]=a[i+1];}
NI void mixsz(short*a,unsigned char*b,int n){for(int i=0;i<n;i++)a[i]=b[i];}
NI void mixsz2(unsigned char*a,short*b,int n){for(int i=0;i<n;i++)a[i]=(unsigned char)b[i];}
NI long red(int*a,int*b,int n){long s=0;int t=0;for(int i=0;i<n;i++){a[i]=b[i]+1;t+=a[i];}return t+s;}
NI int redb(int*a,int*b,int n){int t=0;for(int i=0;i<n;i++){a[i]=i;t+=b[i];}return t;}
NI int redc(int*a,int*b,int n){int t=0;for(int i=0;i<n;i++){t+=b[i];a[i]=i;}return t;}
NI void tmp(int*a,int*b,int n){for(int i=0;i<n;i++){int x=b[i],y=b[i+1];a[i]=x+y;}}
NI void tmp2(int*a,int*b,int n){for(int i=0;i<n;i++){int x=b[i];a[i]=x+7;int y=b[i];a[i]+=y;}}
NI void cnd(int*a,int*b,int n){for(int i=0;i<n;i++){if(b[i]>0)a[i]=b[i]+1;else a[i]=-b[i];}}
NI void c16(int*a,int*b){for(int i=0;i<19;i++)a[i]=b[i]+1;}
NI void c16d(int*a){for(int i=0;i<19;i++)a[i]=a[i+2]+1;}
NI void c16o(int*a,int*c){for(int i=0;i<21;i++){a[i]=c[i]*2;c[i]=a[i+1];}}
NI void down(int*a,int*b,int n){for(int i=n-1;i>=0;i--)a[i]=b[i]+1;}
NI void res(float*restrict a,const float*restrict b,int n){for(int i=0;i<n;i++)a[i]=b[i]+1;}
NI void cpy(int*a,int*b,int*c,int n){for(int i=0;i<n;i++){c[i]=b[i+1];a[i]=b[i];}}
struct Q{int n;float**fs;int*rw[6];float w;};static struct Q*gq;static float*rowt[6];static int*irow[6];
NI void r1(struct Q*q,float*restrict a,int k,int n){for(int g=0;g<n;g++){float y1=q->fs[k][g],y2=q->fs[k+1][g];a[g]=y1*2.f-y2+q->w;}}
NI void r2(int**m,int k,int n){for(int g=0;g<n;g++)m[k][g]=m[k+1][g]+1;}
NI void r3(struct Q*q,int k,int n){for(int g=0;g<n;g++)q->rw[k][g]+=q->rw[k+1][g];}
NI void r4(long*a,long**m,int n){for(int g=0;g<n;g++)a[g]=m[1][g]+1;}
NI int r5(int**m,int k,int n){int s=0;for(int g=0;g<n;g++)s+=m[k][g];return s;}
NI void r6(float**m,int n){for(int k=1;k<5;k++)for(int g=0;g<n;g++)m[k][g]=m[k-1][g]*.5f+m[k][g];}
NI void r7(int**m,int n){for(int g=1;g<n;g++)m[2][g]=m[2][g-1]+m[1][g];}
NI void r8(int**m,int*c,int n){for(int g=0;g<n;g++){if(c[g]>0)m[1][g]=m[2][g];}}
static long Ls[200];static long*Lp[3];
static void init(void){for(int i=0;i<N+80;i++){A[i]=i*7919%1013-500;F[i]=A[i]*.25f;C[i]=A[i];S[i]=A[i]*9;D[i]=A[i]*.5;}}
static unsigned H;
static void h(void){unsigned x=2166136261u;const void*p[]={A,F,C,S,D};size_t z[]={sizeof A,sizeof F,sizeof C,sizeof S,sizeof D};
 for(int k=0;k<5;k++)for(size_t i=0;i<z[k];i++)x=(x^((unsigned char*)p[k])[i])*16777619u;H=H*31+x;}
int main(void){
 int ns[]={0,1,3,7,8,9,10,15,16,17,23,24,31,33,40,63,64,65,100};
#define R(nm,call) H=0;for(int k=0;k<19;k++){int n=ns[k];for(int o=0;o<40;o++){int*p=A+40,*q=A+20+o,*r=A+60-o;float*fp=F+40,*fq=F+20+o,*fr=F+60-o;double*dp=D+40,*dq=D+20+o,*dr=D+60-o;unsigned char*cp=C+40,*cq=C+o*2;short*sp=S+40,*sq=S+20+o;(void)p;(void)q;(void)r;(void)fp;(void)fq;(void)fr;(void)dp;(void)dq;(void)dr;(void)cp;(void)cq;(void)sp;(void)sq;init();long z=0;call;H+=z;h();}}printf("%s %08x\n",nm,H);
 R("del",del(q,n)) R("ahead",ahead(p,q,n)) R("aheadm",aheadm(p,o-20,n)) R("two",two(p,q,r,n)) R("two2",two(q,p,p+o%3,n)) R("after",after(p,q,r,n)) R("after2",after(p,q,p,n)) R("after3",after(q,p,q,n)) R("after1",after1(p,q,n))
 R("mixed",mixed(p,q,n)) R("anti2",anti2(p,q,n)) R("wrong",wrong(p,q,n)) R("stst",stst(p,q,n)) R("stst1",stst1(q,n)) R("stst2",stst2(q,n)) R("fl",fl(fp,fq,fr,n)) R("fl2",fl(fp,fq,fq+1,n)) R("dl",dl(dp,dq,dr,n)) R("dl2",dl(dq,dp,dp,n))
 R("by",by(cp,cq,n)) R("by2",by2(cp,cq,n)) R("sh",sh(sp,sq,n)) R("shc",shc(sp,sq,n)) R("bydel",bydel(cq,n)) R("mixsz",mixsz((short*)(C+40),cq,n/2)) R("mixsz2",mixsz2(cp,(short*)(C+o*2),n/2))
 R("red",z=red(p,q,n)) R("redb",z=redb(p,q,n)) R("redc",z=redc(p,q,n)) R("tmp",tmp(p,q,n)) R("tmp2",tmp2(p,q,n)) R("cnd",cnd(p,q,n)) R("c16",c16(p,q)) R("c16d",c16d(q)) R("c16o",c16o(p,q)) R("down",down(p,q,n)) R("res",res(fp,fp+n+o,n/4)) R("cpy",cpy(p,q,r,n))
 static struct Q QQ;gq=&QQ;QQ.fs=rowt;QQ.w=1.5f;
#define RI for(int z_=0;z_<6;z_++){rowt[z_]=F+30*z_+(z_&1)*o;QQ.rw[z_]=irow[z_]=A+30*z_+(z_&1)*o;}
 R("r1",RI r1(&QQ,F+200,1,n/2)) R("r2",RI r2(irow,2,n)) R("r3",RI r3(&QQ,2,n)) R("r5",RI z=r5(irow,3,n)) R("r6",RI r6(rowt,n)) R("r7",RI r7(irow,n)) R("r8",RI r8(irow,A+9,n))
 {static long big[300];static long x[400];for(int o=0;o<4;o++)for(int n=1;n<40;n++){for(int i=0;i<400;i++)x[i]=i;for(int i=0;i<300;i++)big[i]=i*3;long**m=(long**)(x+100);m[1]=big;/* the store may hit the row pointer itself */ r4(x+102-n-o,m,n);long z=0;for(int i=0;i<400;i++)if(i!=101)z=z*31+x[i];H=H*33+z;}printf("self %08x\n",H);}
 return 0;}
