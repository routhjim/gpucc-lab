#include <stdio.h>
int f(int x){
  switch (x) {
    case 0: return 100; case 1: return 101; case 2: return 102; case 3: return 103; case 40: return 140;
    case 5: return 105; case -6: return 94; case 7: return 107; case 8: return 108; case 9: return 109;
    case 1000: return 1100; case 11: return 111; case 12: return 112; case 13: return 113; case 14: return 114;
    case 15: return 115; case 16: return 116; case 17: return 117; case 18: return 118; case 19: return 119;
  }
  return -1;
}
int g(unsigned char c){ int r = 0; switch (c) { case 'a': r=1; break; case 'b': r=2; break; case 'c': case 'd': r=3; break; case 'e': r=5; break; case 'f': r=6; break; case 'g': r=7; break; case 'h': r=8; break; case 'z': r=26; break; default: r=-2; } return r; }
int main(void){ long s=0; for (int i=-20;i<1100;i++) s = s*31 + f(i); for (int i=0;i<256;i++) s = s*7 + g((unsigned char)i); printf("%ld\n", s); return 0; }
