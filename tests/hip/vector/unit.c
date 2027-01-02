#include <stdio.h>
#define NI __attribute__((noinline))
static float a[400],b[400],c[400];static double d[400];static int x[400];
NI void s1(float*restrict y,int inc,int n){for(int i=0;i<n;i++)y[i*inc]+=b[i];}
NI void s2(int n1,int n3,int n){for(int i=n1-1;i<n;i+=n3)a[i]+=b[i];}
NI void s3(int inc,int n){for(int i=0;i<n-1;i+=inc)a[i]=a[i+inc]+b[i];}
NI void s4(int n,double k,double*p,int ix,int iy){for(int i=0;i<n;i++)p[iy*i+200]+=k*p[i*ix];}
NI void s5(long s,int n){long i;for(i=3;i<=n;i+=s){x[i]=x[i]*3+(int)s;}x[0]+=i;}
NI void s6(unsigned s,int n){for(unsigned i=0;i<n;i+=s)x[i]=7*s+x[i];}
NI int s7(int s,int n){int t=0;for(int i=0;i<n;i+=s)t+=x[i]*s;return t;}
NI void s8(int s,int n){for(int i=0;i<n;i+=s){x[i]=s;if(x[i+1]==5)s=1;}}
int main(void){for(int r=0;r<400;r++){a[r]=r*.5f;b[r]=400-r;d[r]=r;x[r]=r*37%101;}
 for(int n=0;n<60;n++)for(int s=1;s<4;s++){s1(a,s,n);s1(a+300,-s,n);s2(s,s,n);s3(s,n);s4(n,.5,d,s,1);s4(n,.25,d,1,s);s4(n,.125,d,1,1);s5(s,n);s6(s,n);a[0]+=s7(s,n);s8(s,n);}
 double t=0;unsigned h=0;for(int i=0;i<400;i++){t=t*.99+a[i]+d[i];h=h*31+x[i];if(i%40==0)printf("%g %g %d\n",a[i],d[i],x[i]);}printf("%.17g %u\n",t,h);}
