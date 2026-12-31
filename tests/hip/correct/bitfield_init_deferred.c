/* Designated bit-field members in a struct initializer that takes the parallel (deferred) path - a variable in a named section, or a long initializer - were each written as a whole word: the last one landed at bit 0 and the others were lost (Linux struct apic: "Leaving ESR disabled"). */
#include <stdio.h>
typedef unsigned int u32; enum { K_FALSE = 0, K_TRUE = 1 };
struct apic {
    void (*a)(void);
    void (*b)(void);
    u32 disable_esr : 1, dest_mode_logical : 1, x2apic_set_max_apicid : 1, nmi_to_offline_cpu : 1;
    unsigned int (*calc)(unsigned int);
    unsigned int max_id;
    void (*c)(void);
    const char *name;
};
static void fa(void) {} static void fb(void) {} static void fc(void) {}
static unsigned int calc(unsigned int x) { return x; }
static struct apic one __attribute__((__section__(".data..ro_after_init"))) = {
    .name = "physical flat",
    .dest_mode_logical = K_FALSE,
    .disable_esr = 0,
    .max_id = 0xFE,
    .calc = calc,
    .a = fa,
    .b = fb,
    .nmi_to_offline_cpu = K_TRUE,
    .c = fc,
};
static struct apic two = { .dest_mode_logical = 1, .disable_esr = 0, .a = fa, .x2apic_set_max_apicid = 1, .b = fb, .nmi_to_offline_cpu = K_TRUE };
struct big { int pad[40]; unsigned int f0 : 3, f1 : 5, f2 : 1; int tail; };
static struct big three = { .pad = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40 },
                            .f1 = 19, .f0 = 5, .tail = 77, .f2 = 1 };
int main(void)
{
    printf("%d %d %d %d %d\n", three.f0, three.f1, three.f2, three.tail, three.pad[39]);
    printf("%d %d %d %d %x %d %s\n", one.disable_esr, one.dest_mode_logical, one.x2apic_set_max_apicid, one.nmi_to_offline_cpu, one.max_id, one.calc(7), one.name);
    printf("%d %d %d %d %d\n", two.disable_esr, two.dest_mode_logical, two.x2apic_set_max_apicid, two.nmi_to_offline_cpu, two.a == fa);
    return 0;
}
