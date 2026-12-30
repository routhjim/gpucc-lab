// perf_event_open launcher: cnt <cmd> [args]  runs the command and prints its user-mode counters
// (instructions, cycles, branches, branch misses, L1D read misses; children included) on stderr.
// Exit status: the command's. Used by speclike.py.
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
static int ev(uint32_t type, uint64_t cfg, pid_t pid){ struct perf_event_attr a; memset(&a,0,sizeof a); a.type=type; a.size=sizeof a; a.config=cfg; a.disabled=1; a.exclude_kernel=1; a.exclude_hv=1; a.inherit=1; a.enable_on_exec=1; return syscall(SYS_perf_event_open,&a,pid,-1,-1,0); }
int main(int c,char**v){ int p[2]; pipe(p); pid_t pid=fork(); if(!pid){ char b; close(p[1]); read(p[0],&b,1); execvp(v[1],v+1); _exit(127);} 
 int f[5]; uint64_t cfg[5]={PERF_COUNT_HW_INSTRUCTIONS,PERF_COUNT_HW_CPU_CYCLES,PERF_COUNT_HW_BRANCH_INSTRUCTIONS,PERF_COUNT_HW_BRANCH_MISSES,PERF_COUNT_HW_CACHE_L1D|(PERF_COUNT_HW_CACHE_OP_READ<<8)|(PERF_COUNT_HW_CACHE_RESULT_MISS<<16)};
 for(int i=0;i<5;i++) f[i]=ev(i==4?PERF_TYPE_HW_CACHE:PERF_TYPE_HARDWARE,cfg[i],pid);
 close(p[0]); write(p[1],"x",1); int st; waitpid(pid,&st,0); uint64_t r[5]={0}; for(int i=0;i<5;i++) if(f[i]>=0) read(f[i],&r[i],8);
 fprintf(stderr,"CNT instr %llu cycles %llu branches %llu brmiss %llu l1dmiss %llu\n",(unsigned long long)r[0],(unsigned long long)r[1],(unsigned long long)r[2],(unsigned long long)r[3],(unsigned long long)r[4]); return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); }
