/* D3Q19 lattice-Boltzmann kernel (BGK collision, two-grid pull streaming, bounce-back walls).
 *
 * Written for the gpucc-lab benchmark set (scripts/suites/speclike.py) as a stand-in for the kind of
 * work SPEC CPU 2017's 519.lbm does. It is NOT the SPEC benchmark and shares no code with it: same
 * lattice and collision model, our own program, geometry and sizes.
 *
 * Flow: a channel along x with solid walls at the y and z faces and a solid sphere in the first
 * third; periodic in x; driven by a constant body force. Double precision, structure-of-cells
 * layout (19 doubles per cell), so one time step streams through 2 * 19 * 8 * NX*NY*NZ bytes
 * (about 420 MB at the default 160 x 96 x 90).
 *
 * usage: speclike_lbm [steps [nx ny nz]]
 * Output: mass, momentum and a few sampled densities; deterministic, to be compared between compilers
 * (no -ffast-math: the sums are sequential and must be evaluated in source order).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q 19

static const int cx[Q] = { 0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0 };
static const int cy[Q] = { 0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1 };
static const int cz[Q] = { 0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1 };
static const int opp[Q] = { 0, 2, 1, 4, 3, 6, 5, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15 };
static const double wt[Q] = { 1.0 / 3,
    1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18,
    1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36,
    1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36 };

static int NX = 160, NY = 96, NZ = 90;
static const double OMEGA = 1.7, FORCE = 1e-5;

#define CELL(x, y, z) ((((size_t)(z) * NY + (y)) * NX + (x)) * Q)

static void init(double *f, unsigned char *solid)
{
    double r = NY < NZ ? NY / 5.0 : NZ / 5.0, sx = NX / 3.0, sy = NY / 2.0 + 1.5, sz = NZ / 2.0 - 0.5;
    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++) {
                double dx = x - sx, dy = y - sy, dz = z - sz;
                int s = y == 0 || y == NY - 1 || z == 0 || z == NZ - 1 || dx * dx + dy * dy + dz * dz < r * r;
                solid[((size_t)z * NY + y) * NX + x] = (unsigned char)s;
                double rho = 1.0 + 0.01 * ((x * 7 + y * 13 + z * 29) % 17 - 8) / 8.0;   /* small fixed perturbation */
                double *c = f + CELL(x, y, z);
                for (int i = 0; i < Q; i++)
                    c[i] = wt[i] * rho;
            }
}

/* One time step: pull the populations from the neighbours of src (bounce back from solid ones),
 * relax towards equilibrium, write to dst. */
static void step(const double *restrict src, double *restrict dst, const unsigned char *solid)
{
    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++) {
                size_t cell = ((size_t)z * NY + y) * NX + x;
                double *out = dst + cell * Q;
                if (solid[cell]) {
                    memcpy(out, src + cell * Q, Q * sizeof(double));
                    continue;
                }
                double fl[Q], rho = 0.0, ux = 0.0, uy = 0.0, uz = 0.0;
                for (int i = 0; i < Q; i++) {
                    int xs = x - cx[i], ys = y - cy[i], zs = z - cz[i];
                    if (xs < 0) xs += NX; else if (xs >= NX) xs -= NX;      /* periodic in x; y and z never leave: walls */
                    size_t nb = ((size_t)zs * NY + ys) * NX + xs;
                    double v = solid[nb] ? src[cell * Q + opp[i]] : src[nb * Q + i];
                    fl[i] = v;
                    rho += v;
                    ux += v * cx[i];
                    uy += v * cy[i];
                    uz += v * cz[i];
                }
                ux = ux / rho + FORCE / OMEGA;
                uy /= rho;
                uz /= rho;
                double usq = 1.5 * (ux * ux + uy * uy + uz * uz);
                for (int i = 0; i < Q; i++) {
                    double cu = 3.0 * (cx[i] * ux + cy[i] * uy + cz[i] * uz);
                    double feq = wt[i] * rho * (1.0 + cu + 0.5 * cu * cu - usq);
                    out[i] = fl[i] + OMEGA * (feq - fl[i]);
                }
            }
}

static void report(const double *f, const unsigned char *solid, int t)
{
    double mass = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    for (int z = 0; z < NZ; z++)
        for (int y = 0; y < NY; y++)
            for (int x = 0; x < NX; x++) {
                if (solid[((size_t)z * NY + y) * NX + x])
                    continue;
                const double *c = f + CELL(x, y, z);
                for (int i = 0; i < Q; i++) {
                    mass += c[i];
                    mx += c[i] * cx[i];
                    my += c[i] * cy[i];
                    mz += c[i] * cz[i];
                }
            }
    printf("step %d mass %.12e momentum %.12e %.12e %.12e\n", t, mass, mx, my, mz);
    for (int k = 1; k <= 4; k++) {
        int x = NX * k / 5, y = NY * k / 5, z = NZ * (5 - k) / 5;
        const double *c = f + CELL(x, y, z);
        double rho = 0.0;
        for (int i = 0; i < Q; i++)
            rho += c[i];
        printf("  rho(%d,%d,%d) = %.12e\n", x, y, z, rho);
    }
}

int main(int argc, char **argv)
{
    int steps = argc > 1 ? atoi(argv[1]) : 12;
    if (argc > 4) {
        NX = atoi(argv[2]);
        NY = atoi(argv[3]);
        NZ = atoi(argv[4]);
    }
    if (steps < 1 || NX < 8 || NY < 8 || NZ < 8) {
        fprintf(stderr, "usage: %s [steps [nx ny nz]]\n", argv[0]);
        return 2;
    }
    size_t cells = (size_t)NX * NY * NZ;
    double *a = malloc(cells * Q * sizeof(double)), *b = malloc(cells * Q * sizeof(double));
    unsigned char *solid = malloc(cells);
    if (!a || !b || !solid) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    init(a, solid);
    memcpy(b, a, cells * Q * sizeof(double));
    printf("D3Q19 %d x %d x %d, %d steps, %.0f MB per grid\n", NX, NY, NZ, steps, cells * Q * sizeof(double) / 1048576.0);
    report(a, solid, 0);
    for (int t = 1; t <= steps; t++) {
        step(a, b, solid);
        double *tmp = a;
        a = b;
        b = tmp;
        if (t == steps / 2)
            report(a, solid, t);
    }
    report(a, solid, steps);
    free(a);
    free(b);
    free(solid);
    return 0;
}
