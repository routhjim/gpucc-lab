// ERROR: per-file limit exceeded: initialized data
/* 1.25 GB of initialized data in one file is over gpucc's hard limit: it must say so. */
static char huge[0x50000000] = { 1 };
static int after = 7;
int main(void) { return huge[0] + after; }
