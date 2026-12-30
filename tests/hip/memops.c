#include <stdio.h>
#include <string.h>
#include <stdint.h>
static uint64_t rd64(const void* p){ uint64_t v; memcpy(&v, p, sizeof(v)); return v; }
static uint32_t rd32(const void* p){ uint32_t v; memcpy(&v, p, 4); return v; }
static void cp16(void* d, const void* s){ char b[16]; memcpy(b, s, 16); memcpy(d, b, 16); }
int main(void){ unsigned char buf[96], out[96]; for (int i=0;i<96;i++) buf[i]=(unsigned char)(i*37+11);
  memset(out, 0xAB, 64); memset(out+64, 0, 32); memcpy(out+3, buf+5, 13); memcpy(out+20, buf, 37); memmove(out+41, out+40, 16); memmove(out+70, out+72, 8); cp16(out+60, buf+60);
  unsigned long h = rd64(buf+1) ^ rd32(buf+9); for (int i=0;i<96;i++) h = h*131 + out[i]; void* r = memcpy(out, buf, 8); h += (unsigned long)((unsigned char*)r - out) + out[7];
  printf("%lu\n", h); return 0; }
