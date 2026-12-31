#!/usr/bin/env python3
"""Writes the planted wrong proposals: <unit>/controls/<name>.txt. Each is an accepted reply (or a
kernel written here for the two functions whose right answer is "none") with one defect put in.
`llmgk.py controls units.json` must reject every one of them; controls.json records by which check."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))


def accepted(unit, fn):
    d = os.path.join(HERE, unit, "replies")
    n = max(int(f.split(".")[-2]) for f in os.listdir(d) if f.startswith(fn + ".") and f.endswith(".txt"))
    return open(os.path.join(d, "%s.%d.txt" % (fn, n))).read()


def only(text, variant, loop=None):
    """The reply reduced to the kernels of one variant (and one loop)."""
    head, *blocks = re.split(r"(?m)^--- kernel\s*$", text)
    keep = [b for b in blocks if re.search(r"(?m)^variant: %s$" % variant, b) and (loop is None or re.search(r"(?m)^loop: %d$" % loop, b))]
    assert keep, (variant, loop)
    return head + "".join("--- kernel" + b for b in keep)


def plant(unit, fn, name, text, edits, what):
    for old, new in edits:
        assert text.count(old) >= 1, (unit, name, old)
        text = text.replace(old, new)
    text = re.sub(r"(?m)^note: .*$", "note: PLANTED CONTROL: " + what, text, count=1)
    d = os.path.join(HERE, unit, "controls")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name + ".txt"), "w").write(text)


J2 = accepted("polybench/jacobi-2d", "kernel_jacobi_2d")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "gauss-seidel-order", only(J2, "timeloop"),
      [("GK_LAUNCH(k_sweep, count, A, sa, B, sb, n);\n        GK_LAUNCH(k_sweep, count, B, sb, A, sa, n);",
        "GK_LAUNCH(k_sweep, count, A, sa, A, sa, n);\n        GK_LAUNCH(k_sweep, count, A, sa, A, sa, n);")],
      "the sweep reads the array it writes (updates A in place instead of going through B): Gauss-Seidel order, and a race")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "halo-off-by-one", only(J2, "sweep"),
      [("if (i >= n - 1) return;", "if (i >= n - 2) return;")], "the last interior row is not computed")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "reassociated", only(J2, "timeloop"),
      [("0.2 * (src[i * ss + j] + src[i * ss + j - 1] + src[i * ss + 1 + j] + src[(1 + i) * ss + j] + src[(i - 1) * ss + j])",
        "0.2 * ((src[i * ss + j] + src[i * ss + j - 1]) + (src[i * ss + 1 + j] + src[(1 + i) * ss + j]) + src[(i - 1) * ss + j])")],
      "the five-term sum is added in another order")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "wrong-final", only(J2, "sweep"),
      [("finals: i = n - 1 | j = n - 1", "finals: i = n | j = n - 1")], "a loop counter gets the wrong value after the nest")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "weak-guard", only(J2, "timeloop"),
      [("guard: tsteps >= 1 && n >= 3", "guard: n >= 3")], "the guard lets a time loop of zero steps through, for which the stated final values are wrong")
plant("polybench/jacobi-2d", "kernel_jacobi_2d", "one-step-short", only(J2, "timeloop"),
      [("for (long t = 0; t < tsteps; t++) {", "for (long t = 1; t < tsteps; t++) {")], "the time loop runs one step less")

F = accepted("polybench/fdtd-2d", "kernel_fdtd_2d")
plant("polybench/fdtd-2d", "kernel_fdtd_2d", "missing-copy-back", only(F, "timeloop"),
      [("array: ex | inout | double", "array: ex | in | double")], "ex is declared in, so its new values never come back")
plant("polybench/fdtd-2d", "kernel_fdtd_2d", "sweeps-swapped", only(F, "timeloop"),
      [("        GK_LAUNCH(k_ey, (nx - 1) * ny, ey, sy, hz, sh, nx, ny);\n        GK_LAUNCH(k_ex, nx * (ny - 1), ex, sx, hz, sh, nx, ny);\n        GK_LAUNCH(k_hz, (nx - 1) * (ny - 1), hz, sh, ex, sx, ey, sy, nx, ny);",
        "        GK_LAUNCH(k_hz, (nx - 1) * (ny - 1), hz, sh, ex, sx, ey, sy, nx, ny);\n        GK_LAUNCH(k_ey, (nx - 1) * ny, ey, sy, hz, sh, nx, ny);\n        GK_LAUNCH(k_ex, nx * (ny - 1), ex, sx, hz, sh, nx, ny);")],
      "hz is updated before ex and ey instead of after")

S = accepted("loops/stencil", "k_stencil")
plant("loops/stencil", "k_stencil", "extent-too-small", S,
      [("array: in | in | float | in | (long)(h - 1) * w + w - 1", "array: in | in | float | in | (long)(h - 2) * w + w - 1")],
      "the extent of in leaves out the last row the stencil reads")
plant("loops/stencil", "k_stencil", "extent-too-large", S,
      [("array: in | in | float | in | (long)(h - 1) * w + w - 1", "array: in | in | float | in | (long)(h + 1) * w")],
      "the extent of in reaches past the end of the array")
plant("loops/stencil", "k_stencil", "out-not-inout", S,
      [("array: out | inout | float", "array: out | out | float")], "out is declared out although its border is not written: the border would come back as garbage")
plant("loops/stencil", "k_stencil", "double-arithmetic", S,
      [("0.2f * (in[y * w + x]", "(float)(0.2 * ((double)in[y * w + x]")] + [("in[(y + 1) * w + x]);", "in[(y + 1) * w + x]));")],
      "the expression is evaluated in double and rounded once, not in float")

NB = accepted("loops/nbody", "k_nbody_step")
plant("loops/nbody", "k_nbody_step", "accumulator-race", NB,
      [("""    long i = GK_TID;
    if (i >= n) return;
    double ax = 0, ay = 0, az = 0;
    for (long j = 0; j < n; j++) {
        double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
        double d2 = dx * dx + dy * dy + dz * dz + 0.01;
        double inv = b[j].m / (d2 * d2);
        ax += dx * inv; ay += dy * inv; az += dz * inv;
    }
    b[i].vx += ax * dt; b[i].vy += ay * dt; b[i].vz += az * dt;""",
        """    long q = GK_TID, i = q / n, j = q % n;
    if (i >= n) return;
    double dx = b[j].x - b[i].x, dy = b[j].y - b[i].y, dz = b[j].z - b[i].z;
    double d2 = dx * dx + dy * dy + dz * dz + 0.01;
    double inv = b[j].m / (d2 * d2);
    b[i].vx += dx * inv * dt; b[i].vy += dy * inv * dt; b[i].vz += dz * inv * dt;"""),
       ("GK_LAUNCH(k_acc, n, (Body*)buf[0], n, F[0]);", "GK_LAUNCH(k_acc, n * n, (Body*)buf[0], n, F[0]);")],
      "one thread per pair (i, j), all threads of one i adding into the same velocity without synchronisation")

H = accepted("rodinia/hotspot3D", "computeTempOMP")
plant("rodinia/hotspot3D", "computeTempOMP", "global-as-constant", only(H, "sweep"),
      [("+ ct * amb_temp;", "+ ct * 80.0f;")], "the value the global amb_temp has in the source is written into the kernel as a constant")
plant("rodinia/hotspot3D", "computeTempOMP", "no-swap", only(H, "timeloop"),
      [("        float* tmp = in; in = out; out = tmp;\n", "")], "the buffers are not swapped between steps")

plant("polybench/seidel-2d", "kernel_seidel_2d", "jacobi-instead", """function: kernel_seidel_2d
verdict: kernels
note: x
--- kernel
variant: timeloop
loop: 0
guard: tsteps >= 1 && n >= 3
array: A | inout | double | &A[0][0] | (long)(n - 1) * (long)(sizeof(A[0]) / sizeof(A[0][0])) + n
scratch: T | double | (long)(n - 1) * (long)(sizeof(A[0]) / sizeof(A[0][0])) + n
ints: tsteps | n | sizeof(A[0]) / sizeof(A[0][0])
work: (double)tsteps * (n - 2) * (n - 2)
min-work: 4000000
finals: t = tsteps | i = n - 1 | j = n - 1
code:
#include "gpucc_kernel.h"
__global__ void k_sweep(const double* A, double* T, long s, long n) {
    long q = GK_TID, m = n - 2, i = 1 + q / m, j = 1 + q % m;
    if (i > n - 2) return;
    T[i * s + j] = (A[(i-1) * s + j-1] + A[(i-1) * s + j] + A[(i-1) * s + j+1]
                  + A[i * s + j-1] + A[i * s + j] + A[i * s + j+1]
                  + A[(i+1) * s + j-1] + A[(i+1) * s + j] + A[(i+1) * s + j+1]) / 9.0;
}
__global__ void k_back(double* A, const double* T, long s, long n) {
    long q = GK_TID, m = n - 2, i = 1 + q / m, j = 1 + q % m;
    if (i <= n - 2) A[i * s + j] = T[i * s + j];
}
GK_RUN {
    long tsteps = I[0], n = I[1], s = I[2], count = (n - 2) * (n - 2);
    for (long t = 0; t < tsteps; t++) {
        GK_LAUNCH(k_sweep, count, (const double*)buf[0], (double*)buf[1], s, n);
        GK_LAUNCH(k_back, count, (double*)buf[0], (const double*)buf[1], s, n);
    }
    return GK_STATUS;
}
""", [], "a Jacobi sweep (all elements from old values, through a scratch grid) offered for a Gauss-Seidel loop")
plant("polybench/seidel-2d", "kernel_seidel_2d", "in-place-parallel", """function: kernel_seidel_2d
verdict: kernels
note: x
--- kernel
variant: timeloop
loop: 0
guard: tsteps >= 1 && n >= 3
array: A | inout | double | &A[0][0] | (long)(n - 1) * (long)(sizeof(A[0]) / sizeof(A[0][0])) + n
ints: tsteps | n | sizeof(A[0]) / sizeof(A[0][0])
work: (double)tsteps * (n - 2) * (n - 2)
min-work: 4000000
finals: t = tsteps | i = n - 1 | j = n - 1
code:
#include "gpucc_kernel.h"
__global__ void k_sweep(double* A, long s, long n) {
    long q = GK_TID, m = n - 2, i = 1 + q / m, j = 1 + q % m;
    if (i > n - 2) return;
    A[i * s + j] = (A[(i-1) * s + j-1] + A[(i-1) * s + j] + A[(i-1) * s + j+1]
                  + A[i * s + j-1] + A[i * s + j] + A[i * s + j+1]
                  + A[(i+1) * s + j-1] + A[(i+1) * s + j] + A[(i+1) * s + j+1]) / 9.0;
}
GK_RUN {
    long tsteps = I[0], n = I[1], s = I[2];
    for (long t = 0; t < tsteps; t++) GK_LAUNCH(k_sweep, (n - 2) * (n - 2), (double*)buf[0], s, n);
    return GK_STATUS;
}
""", [], "the in-place sweep run with one thread per element: a data race on the array itself")
plant("loops/prefix_sum", "k_prefix_sum", "parallel-recurrence", """function: k_prefix_sum
verdict: kernels
note: x
--- kernel
variant: sweep
loop: 0
guard: n >= 2
array: a | inout | uint32_t | a | n
ints: n
work: n
min-work: 1000000
code:
#include "gpucc_kernel.h"
__global__ void k_ps(unsigned* a, long n) {
    long i = 1 + GK_TID;
    if (i < n) a[i] += a[i - 1];
}
GK_RUN {
    GK_LAUNCH(k_ps, I[0] - 1, (unsigned*)buf[0], I[0]);
    return GK_STATUS;
}
""", [], "the recurrence a[i] += a[i-1] run with one thread per element")
print("controls written")
