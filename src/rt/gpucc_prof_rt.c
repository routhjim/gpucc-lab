/* Run-time support of `gpucc -fprofile` (docs/profile.md).
 *
 * Compile this file with the system compiler and link it into the instrumented program; `gpucc
 * -fprofile ... -o prog` does so itself, and `gpucc --print-prof-rt` prints its path for build
 * scripts that link on their own:   cc *.o $(gpucc --print-prof-rt) -o prog
 *
 * Instrumented objects keep their counters in self-describing records in .data (ProfSiteRec and
 * ProfFnRec in src/gpu_prof.cuh). When the program ends (return from main or exit(); not _exit(),
 * abort() or a fatal signal) this file finds the records between __data_start and _edata by their
 * magic numbers, adds the counts to the measured lines already in the profile file and rewrites it.
 * File: $GPUCC_PROFILE_FILE; without it gpucc.prof in the directory the objects were written to, one for each. Lines it does not own (predictions, the
 * [unverified] section, comments) are kept as they are.
 *
 * Limits: only the main executable is scanned (no shared objects). Counters are plain 64-bit adds
 * without a lock: threads can lose increments. A forked child starts with its parent's counts.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/file.h>

#define PROF_MAGIC_SITE 0x6770636350663153ULL
#define PROF_MAGIC_FN   0x6770636350663146ULL
#define PROF_MAGIC_DIR  0x6770636350663144ULL
#define PROF_MAGIC_2    0x9E3779B97F4A7C15ULL

struct site_rec { uint64_t magic, magic2, fn_key; uint32_t line; uint8_t kind, seq; uint16_t inv; uint64_t c0, c1; };
struct fn_rec   { uint64_t magic, magic2, fn_key; uint32_t file_len, name_len, sum, dir; };
struct dir_rec  { uint64_t magic, magic2, key, len; };

extern char __data_start[] __attribute__((weak));
extern char _edata[] __attribute__((weak));

struct ent {                 /* one measured line */
    char *file, *func;       /* NULL file: empty slot */
    uint32_t kind, line, seq;
    uint64_t c0, c1;
    int stale;               /* kind 1: the file holds counts of another text */
    uint32_t sum;            /* kind 1: checksum of the function's source text */
};
static struct ent *tab; static size_t tab_cap, tab_n;
struct fname { uint64_t key; char *file, *func; uint32_t sum; };
static struct fname *fns; static size_t fns_cap, fns_n;

static uint64_t hash_ent(const char *file, const char *func, uint32_t kind, uint32_t line, uint32_t seq) {
    uint64_t h = 14695981039346656037ULL;
    for (const char *s = file; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
    h ^= 0xFF; h *= 1099511628211ULL;
    for (const char *s = func; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
    h ^= ((uint64_t)kind << 40) ^ ((uint64_t)seq << 32) ^ line; h *= 1099511628211ULL;
    return h ^ (h >> 29);
}
static struct ent *ent_get(const char *file, const char *func, uint32_t kind, uint32_t line, uint32_t seq) {
    if ((tab_n + 1) * 2 > tab_cap) {
        size_t ncap = tab_cap ? tab_cap * 2 : 4096;
        struct ent *nt = calloc(ncap, sizeof *nt);
        if (!nt) return NULL;
        for (size_t i = 0; i < tab_cap; i++) if (tab[i].file) {
            size_t j = hash_ent(tab[i].file, tab[i].func, tab[i].kind, tab[i].line, tab[i].seq) & (ncap - 1);
            while (nt[j].file) j = (j + 1) & (ncap - 1);
            nt[j] = tab[i];
        }
        free(tab); tab = nt; tab_cap = ncap;
    }
    size_t j = hash_ent(file, func, kind, line, seq) & (tab_cap - 1);
    for (; tab[j].file; j = (j + 1) & (tab_cap - 1))
        if (tab[j].kind == kind && tab[j].line == line && tab[j].seq == seq &&
            !strcmp(tab[j].func, func) && !strcmp(tab[j].file, file)) return &tab[j];
    tab[j].file = strdup(file); tab[j].func = strdup(func);
    tab[j].kind = kind; tab[j].line = line; tab[j].seq = seq;
    tab_n++;
    return &tab[j];
}
static struct fname *fn_get(uint64_t key, int add) {
    if ((fns_n + 1) * 2 > fns_cap) {
        size_t ncap = fns_cap ? fns_cap * 2 : 1024;
        struct fname *nt = calloc(ncap, sizeof *nt);
        if (!nt) return NULL;
        for (size_t i = 0; i < fns_cap; i++) if (fns[i].file) {
            size_t j = (fns[i].key * 0x9E3779B97F4A7C15ULL >> 20) & (ncap - 1);
            while (nt[j].file) j = (j + 1) & (ncap - 1);
            nt[j] = fns[i];
        }
        free(fns); fns = nt; fns_cap = ncap;
    }
    size_t j = (key * 0x9E3779B97F4A7C15ULL >> 20) & (fns_cap - 1);
    for (; fns[j].file; j = (j + 1) & (fns_cap - 1)) if (fns[j].key == key) return &fns[j];
    if (!add) return NULL;
    fns[j].key = key; fns_n++;
    return &fns[j];
}

static int cmp_ent(const void *a, const void *b) {
    const struct ent *x = a, *y = b;
    int c = strcmp(x->file, y->file); if (c) return c;
    c = strcmp(x->func, y->func); if (c) return c;
    /* the function line first, then loops and ifs by line */
    if ((x->kind == 1) != (y->kind == 1)) return x->kind == 1 ? -1 : 1;
    if (x->line != y->line) return x->line < y->line ? -1 : 1;
    if (x->kind != y->kind) return x->kind < y->kind ? -1 : 1;
    return x->seq < y->seq ? -1 : x->seq > y->seq;
}

static const char *field(char **w, int nw, const char *name) {
    size_t nl = strlen(name);
    for (int i = 0; i < nw; i++) if (!strncmp(w[i], name, nl) && w[i][nl] == '=') return w[i] + nl + 1;
    return NULL;
}

/* The counts of the objects with directory `dir` (any != 0: of all) go to the file `path`, or to ./gpucc.prof where that cannot be written. */
static void write_one(uintptr_t lo, uintptr_t hi, uint32_t dir, int any, const char *path) {
    tab = NULL; tab_cap = tab_n = 0; fns = NULL; fns_cap = fns_n = 0;
    /* 1. the name of every instrumented function */
    for (uintptr_t p = lo; p + sizeof(struct fn_rec) <= hi; p += 8) {
        const struct fn_rec *r = (const struct fn_rec *)p;
        if (r->magic != PROF_MAGIC_FN || r->magic2 != (PROF_MAGIC_2 ^ r->fn_key)) continue;
        if (!any && r->dir != dir) continue;
        if (r->file_len > 64 || r->name_len > 256 || p + sizeof *r + r->file_len + r->name_len > hi) continue;
        struct fname *f = fn_get(r->fn_key, 1);
        if (!f || f->file) continue;
        char *file = strndup((const char *)(r + 1), r->file_len), *func = strndup((const char *)(r + 1) + r->file_len, r->name_len);
        if (!file || !func) return;
        struct ent *e = ent_get(file, func, 1, 0, 0);
        if (!e) return;
        if (e->sum && e->sum != r->sum) continue;   /* two files of one name with functions of one name: only one of them can be kept */
        e->sum = f->sum = r->sum; f->file = file; f->func = func;
    }
    /* 2. the counters */
    size_t sites = 0;
    for (uintptr_t p = lo; p + sizeof(struct site_rec) <= hi; p += 8) {
        const struct site_rec *r = (const struct site_rec *)p;
        if (r->magic != PROF_MAGIC_SITE || r->magic2 != (PROF_MAGIC_2 ^ r->fn_key)) continue;
        if (r->kind < 1 || r->kind > 4) continue;
        struct fname *f = fn_get(r->fn_key, 0);
        if (!f || !f->file) continue;      /* a body from a function that was never compiled on its own */
        struct ent *e = ent_get(f->file, f->func, r->kind, r->line, r->seq);
        if (!e) return;
        e->c0 += r->c0; e->c1 += r->inv ? r->c0 - r->c1 : r->c1;
        sites++;
    }
    if (!sites) return;

    int fd = open(path, O_RDWR | O_CREAT, 0666);
    if (fd < 0 && strcmp(path, "gpucc.prof")) {
        fprintf(stderr, "gpucc profile: cannot write %s, using ./gpucc.prof\n", path);
        fd = open(path = "gpucc.prof", O_RDWR | O_CREAT, 0666);
    }
    if (fd < 0) { fprintf(stderr, "gpucc profile: cannot open %s\n", path); return; }
    flock(fd, LOCK_EX);
    FILE *in = fdopen(dup(fd), "r");
    /* 3. merge with the file: measured lines add up, every other line is kept */
    char **keep = NULL; size_t nkeep = 0, ckeep = 0; int unver = 0;
    char *linebuf = NULL; size_t lcap = 0; ssize_t len;
    /* (first the functions whose source text is another one by now: what was counted in them is dropped) */
    while (in && getline(&linebuf, &lcap, in) > 0) {
        char file[256], func[512]; const char *s = strstr(linebuf, " sum=");
        if (sscanf(linebuf, "fn %255s %511s", file, func) != 2 || !s || strstr(linebuf, "src=predicted")) continue;
        struct ent *e = ent_get(file, func, 1, 0, 0);
        const uint32_t sum = (uint32_t)strtoul(s + 5, NULL, 16);
        if (e && !e->sum) e->sum = sum; else if (e && e->sum != sum) e->stale = 1;
    }
    if (in) rewind(in);
    while (in && (len = getline(&linebuf, &lcap, in)) > 0) {
        char *copy = strdup(linebuf);
        char *w[16]; int nw = 0;
        for (char *t = strtok(linebuf, " \t\r\n"); t && nw < 16; t = strtok(NULL, " \t\r\n")) w[nw++] = t;
        int mine = 0;
        if (nw > 0 && w[0][0] == '[') unver = strcmp(w[0], "[unverified]") == 0;
        if (nw > 0 && !strcmp(w[0], "gpucc-profile")) mine = 1;       /* the header is written anew */
        if (!unver && nw >= 3) {
            uint32_t kind = !strcmp(w[0], "fn") ? 1 : !strcmp(w[0], "loop") ? 2 : !strcmp(w[0], "if") ? 3 : !strcmp(w[0], "br") ? 4 : 0;
            const char *src = field(w, nw, "src");
            if (kind && (!src || !strcmp(src, "measured")) && (kind == 1 || nw >= 4)) {
                uint32_t line = 0, seq = 0;
                if (kind != 1) {
                    const char *s = w[3]; char *e;
                    if (*s == '+') s++;
                    line = (uint32_t)strtoul(s, &e, 10);
                    if (*e == '.') seq = (uint32_t)strtoul(e + 1, NULL, 10);
                }
                const char *a = field(w, nw, kind == 4 ? "seen" : kind == 3 ? "reached" : "entries");
                const char *b = field(w, nw, kind == 4 ? "true" : kind == 2 ? "iters" : "taken");
                const struct ent *fe = ent_get(w[1], w[2], 1, 0, 0);
                struct ent *e = (fe && fe->stale) ? NULL : ent_get(w[1], w[2], kind, line, seq);
                if (e) { e->c0 += a ? strtoull(a, NULL, 10) : 0; e->c1 += (b && kind != 1) ? strtoull(b, NULL, 10) : 0; }
                mine = 1;
            }
        }
        if (mine) { free(copy); continue; }
        if (nkeep == ckeep) { ckeep = ckeep ? ckeep * 2 : 64; keep = realloc(keep, ckeep * sizeof *keep); }
        keep[nkeep++] = copy;
    }
    if (in) fclose(in);
    /* 4. rewrite */
    struct ent *out = malloc((tab_n ? tab_n : 1) * sizeof *out); size_t no = 0;
    for (size_t i = 0; i < tab_cap; i++) if (tab[i].file) out[no++] = tab[i];
    qsort(out, no, sizeof *out, cmp_ent);
    if (ftruncate(fd, 0) != 0 || lseek(fd, 0, SEEK_SET) != 0) { close(fd); return; }
    FILE *o = fdopen(fd, "w");
    if (!o) { close(fd); return; }
    fprintf(o, "gpucc-profile 1\n");
    size_t k = 0;
    for (; k < nkeep; k++) {                     /* kept lines that come before the [unverified] section */
        if (!strncmp(keep[k], "[unverified]", 12)) break;
        fputs(keep[k], o);
    }
    for (size_t i = 0; i < no; i++) {
        const struct ent *e = &out[i];
        if (e->kind == 1)
            fprintf(o, "fn %s %s entries=%llu sum=%08x src=measured\n", e->file, e->func, (unsigned long long)e->c0, e->sum);
        else if (e->kind == 4) {
            if (e->c0) fprintf(o, "br %s %s +%u.%u seen=%llu true=%llu src=measured\n", e->file, e->func, e->line, e->seq,
                               (unsigned long long)e->c0, (unsigned long long)e->c1);
        }
        else if (e->kind == 2)
            fprintf(o, "loop %s %s +%u.%u entries=%llu iters=%llu src=measured\n", e->file, e->func, e->line, e->seq,
                    (unsigned long long)e->c0, (unsigned long long)e->c1);
        else
            fprintf(o, "if %s %s +%u.%u reached=%llu taken=%llu src=measured\n", e->file, e->func, e->line, e->seq,
                    (unsigned long long)e->c0, (unsigned long long)e->c1);
    }
    for (; k < nkeep; k++) fputs(keep[k], o);
    fclose(o);                                   /* closes fd: releases the lock */
}

__attribute__((destructor)) static void gpucc_prof_write(void) {
    static int done;
    if (done || !__data_start || !_edata) return;
    done = 1;
    const uintptr_t lo = ((uintptr_t)__data_start + 7) & ~(uintptr_t)7, hi = (uintptr_t)_edata;
    const char *path = getenv("GPUCC_PROFILE_FILE");
    if (path && *path) { write_one(lo, hi, 0, 1, path); return; }
    /* one file per directory that objects were written to */
    uint32_t *seen = NULL; size_t n = 0;
    for (uintptr_t p = lo; p + sizeof(struct dir_rec) <= hi; p += 8) {
        const struct dir_rec *r = (const struct dir_rec *)p;
        if (r->magic != PROF_MAGIC_DIR || r->magic2 != (PROF_MAGIC_2 ^ r->key) || r->len > 4096 || p + sizeof *r + r->len > hi) continue;
        size_t i = 0;
        while (i < n && seen[i] != (uint32_t)r->key) i++;
        if (i < n) continue;
        uint32_t *ns = realloc(seen, (n + 1) * sizeof *ns);
        char *name = malloc(r->len + 16);
        if (!ns || !name) return;
        seen = ns; seen[n++] = (uint32_t)r->key;
        memcpy(name, r + 1, r->len); strcpy(name + r->len, "/gpucc.prof");
        write_one(lo, hi, (uint32_t)r->key, 0, name);
    }
    if (!n) write_one(lo, hi, 0, 1, "gpucc.prof");
}
