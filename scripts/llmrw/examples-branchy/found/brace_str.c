#include <stdio.h>
#include <string.h>
static const unsigned char buf[3][57] = {
    { "abc" },
    { "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq" },
    { "" }
};
static const size_t buflen[3] = { 3, 56, 1000 };
static const unsigned char sum[2][4] = {
    { 0x23, 0x09, 0x7D, 0x22 },
    { 0x75, 0x38, 0x8B, 0x16 }
};
int main(void) {
    printf("%d %d %d %d | %d %d | %zu %zu | %02x %02x %02x %02x\n", buf[0][0], buf[0][2], buf[0][3], buf[1][0], buf[1][55], buf[2][0],
           buflen[0], buflen[1], sum[0][0], sum[0][3], sum[1][0], sum[1][3]);
    return 0;
}
