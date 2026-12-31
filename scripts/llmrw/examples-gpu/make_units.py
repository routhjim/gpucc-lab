#!/usr/bin/env python3
"""Writes units.json for scripts/llmrw/llmgk.py: one unit per function, with the harness that
calls it (arrays, call, sizes). The harness is the experimenter's, not the model's: a proposal
cannot weaken its own test."""
import json, os

PB = dict(root="PolyBenchC-4.2.1", others=["utilities/polybench.c"], licence="PolyBench/C 4.2.1")
units = []


def pb(name, fn, arrays, call, configs, overlap=None, hint=None):
    units.append(dict(PB, name="polybench/" + name, src="stencils/%s/%s.c" % (name, name), function=fn,
                      flags=["-Iutilities", "-Istencils/" + name], arrays=arrays, call=call, configs=configs,
                      overlap=overlap or [], hint=hint or ""))


def arr(names, ty, count, **kw):
    return [dict(name=n, type=ty, count=count, **kw) for n in names.split()]


pb("jacobi-1d", "kernel_jacobi_1d", arr("A B", "double", "N"), "kernel_jacobi_1d(tsteps, n, A, B);",
   [dict(flags=["-DN=40", "-DTSTEPS=3"], cases=["int n = 40, tsteps = 3;", "int n = 23, tsteps = 2;", "int n = 3, tsteps = 1;",
                                                "int n = 2, tsteps = 2;", "int n = 11, tsteps = 0;"]),
    dict(flags=["-DN=1001", "-DTSTEPS=7"], cases=["int n = 1001, tsteps = 7;", "int n = 514, tsteps = 1;"])],
   overlap=[["A", "B", "5"]])
pb("jacobi-2d", "kernel_jacobi_2d", arr("A B", "double", "(long)N * N"), "kernel_jacobi_2d(tsteps, n, (double(*)[N])A, (double(*)[N])B);",
   [dict(flags=["-DN=24", "-DTSTEPS=3"], cases=["int n = 24, tsteps = 3;", "int n = 17, tsteps = 2;", "int n = 3, tsteps = 1;",
                                                "int n = 2, tsteps = 4;", "int n = 9, tsteps = 0;"]),
    dict(flags=["-DN=67", "-DTSTEPS=5"], cases=["int n = 67, tsteps = 5;", "int n = 40, tsteps = 1;"])],
   overlap=[["A", "B", "N + 1"]])
pb("heat-3d", "kernel_heat_3d", arr("A B", "double", "(long)N * N * N"), "kernel_heat_3d(tsteps, n, (double(*)[N][N])A, (double(*)[N][N])B);",
   [dict(flags=["-DN=12", "-DTSTEPS=3"], cases=["int n = 12, tsteps = 3;", "int n = 7, tsteps = 3;", "int n = 3, tsteps = 3;", "int n = 2, tsteps = 3;"]),
    dict(flags=["-DN=21", "-DTSTEPS=2"], cases=["int n = 21, tsteps = 2;", "int n = 10, tsteps = 2;"]),
    dict(flags=["-DN=9", "-DTSTEPS=1"], cases=["int n = 9, tsteps = 1;"])],
   overlap=[["A", "B", "N * N + N + 1"]],
   hint="the time loop of this function runs to the macro TSTEPS, not to the parameter tsteps")
pb("fdtd-2d", "kernel_fdtd_2d", arr("ex ey hz", "double", "(long)NX * NY") + arr("fict", "double", "TMAX"),
   "kernel_fdtd_2d(tmax, nx, ny, (double(*)[NY])ex, (double(*)[NY])ey, (double(*)[NY])hz, fict);",
   [dict(flags=["-DNX=20", "-DNY=30", "-DTMAX=4"], cases=["int tmax = 4, nx = 20, ny = 30;", "int tmax = 2, nx = 13, ny = 7;", "int tmax = 1, nx = 2, ny = 2;",
                                                          "int tmax = 3, nx = 1, ny = 5;", "int tmax = 3, nx = 5, ny = 1;", "int tmax = 0, nx = 9, ny = 9;"]),
    dict(flags=["-DNX=65", "-DNY=33", "-DTMAX=6"], cases=["int tmax = 6, nx = 65, ny = 33;", "int tmax = 1, nx = 64, ny = 33;"])],
   overlap=[["ex", "ey", "NY + 1"]])
pb("adi", "kernel_adi", arr("u v p q", "double", "(long)N * N"),
   "kernel_adi(tsteps, n, (double(*)[N])u, (double(*)[N])v, (double(*)[N])p, (double(*)[N])q);",
   [dict(flags=["-DN=16", "-DTSTEPS=3"], cases=["int n = 16, tsteps = 3;", "int n = 9, tsteps = 2;", "int n = 3, tsteps = 1;", "int n = 2, tsteps = 1;"]),
    dict(flags=["-DN=47", "-DTSTEPS=2"], cases=["int n = 47, tsteps = 2;", "int n = 30, tsteps = 1;"])],
   overlap=[["p", "q", "N + 1"]])
pb("seidel-2d", "kernel_seidel_2d", arr("A", "double", "(long)N * N"), "kernel_seidel_2d(tsteps, n, (double(*)[N])A);",
   [dict(flags=["-DN=24", "-DTSTEPS=3"], cases=["int n = 24, tsteps = 3;", "int n = 17, tsteps = 2;", "int n = 3, tsteps = 1;", "int n = 2, tsteps = 2;"]),
    dict(flags=["-DN=67", "-DTSTEPS=2"], cases=["int n = 67, tsteps = 2;", "int n = 40, tsteps = 1;"])])

LOOPS = dict(root="@repo", src="tests/hip/loops.c", licence="this repository (MIT)")
units.append(dict(LOOPS, name="loops/stencil", function="k_stencil", arrays=arr("out in", "float", "(long)w * h"), call="k_stencil(out, in, w, h);",
                  configs=[dict(flags=[], cases=["int w = 64, h = 48;", "int w = 33, h = 17;", "int w = 3, h = 3;", "int w = 2, h = 9;",
                                                 "int w = 129, h = 5;", "int w = 7, h = 301;"])],
                  overlap=[["in", "out", "w + 1"]]))
units.append(dict(LOOPS, name="loops/saxpy", function="k_saxpy", arrays=arr("y x", "float", "n > 0 ? n : 1"), call="k_saxpy(y, x, a, n);",
                  configs=[dict(flags=[], cases=["int n = 1000; float a = 0.001f;", "int n = 1; float a = 3.0f;", "int n = 0; float a = 1.0f;",
                                                 "int n = 77777; float a = -2.5f;", "int n = 4097; float a = 1e30f;"])],
                  overlap=[["x", "y", "1"]]))
units.append(dict(LOOPS, name="loops/nbody", function="k_nbody_step", arrays=[dict(name="b", type="Body", count="n", kind="f64")], call="k_nbody_step(b, n, dt);",
                  configs=[dict(flags=[], cases=["int n = 64; double dt = 0.01;", "int n = 1; double dt = 0.01;", "int n = 33; double dt = 0.5;",
                                                 "int n = 257; double dt = 0.001;", "int n = 2; double dt = 0.01;"])]))
units.append(dict(LOOPS, name="loops/prefix_sum", function="k_prefix_sum", arrays=[dict(name="a", type="uint32_t", count="n > 0 ? n : 1", range=[0, 1000000])],
                  call="k_prefix_sum(a, n);",
                  configs=[dict(flags=[], cases=["int n = 1000;", "int n = 1;", "int n = 2;", "int n = 77777;", "int n = 4097;"])]))

HS = "float Cap = 0.5f, Rx = 1.2f, Ry = 0.9f, Rz = 3.3f, dt = 0.01f;"
units.append(dict(name="rodinia/hotspot3D", root="gpu-rodinia/openmp", src="hotspot3D/3D.c", function="computeTempOMP",
                  pre="int omp_get_num_threads(void);   /* the source calls it without a declaration */",
                  others=["@repo/scripts/suites/rodinia_stub/omp_stub.c"], flags=["-I@repo/scripts/suites/rodinia_stub"], licence="Rodinia 3.1",
                  arrays=arr("pIn tIn tOut", "float", "(long)nx * ny * nz"),
                  call="computeTempOMP(pIn, tIn, tOut, nx, ny, nz, Cap, Rx, Ry, Rz, dt, numiter);",
                  configs=[dict(flags=[], cases=["int nx = 16, ny = 12, nz = 4, numiter = 3; " + HS, "int nx = 9, ny = 7, nz = 5, numiter = 2; amb_temp = 55.0f; " + HS,
                                                 "int nx = 1, ny = 1, nz = 1, numiter = 1; amb_temp = 80.0f; " + HS, "int nx = 31, ny = 2, nz = 3, numiter = 1; " + HS,
                                                 "int nx = 2, ny = 33, nz = 8, numiter = 0; " + HS, "int nx = 20, ny = 20, nz = 2, numiter = 6; float Cap = 2.0f, Rx = 0.3f, Ry = 0.4f, Rz = 9.0f, dt = 0.05f;"])],
                  overlap=[["tIn", "tOut", "nx + 1"]]))

WALLS = ("{ long gx, gy, gz; for (gz = 0; gz < NZ; gz++) for (gy = 0; gy < NY; gy++) for (gx = 0; gx < NX; gx++) "
         "if (gy == 0 || gy == NY - 1 || gz == 0 || gz == NZ - 1) solid[((long)gz * NY + gy) * NX + gx] = 1; }")
units.append(dict(name="speclike/lbm", root="@repo", src="scripts/llmrw/examples/src/speclike_lbm.c", function="step", licence="this repository (MIT)",
                  arrays=arr("a b", "double", "(long)NX * NY * NZ * 19") + [dict(name="solid", type="unsigned char", count="(long)NX * NY * NZ", range=[0, 1])],
                  call="step(a, b, solid);", post_fill=WALLS,
                  hint="NX, NY, NZ are file-scope variables set once in main; the harness sets them before each call and puts solid walls (solid = 1) on the y and z faces, as the program's init does",
                  configs=[dict(flags=[], cases=["NX = 10; NY = 9; NZ = 8;", "NX = 8; NY = 8; NZ = 8;", "NX = 17; NY = 5; NZ = 3;", "NX = 3; NY = 3; NZ = 3;",
                                                 "NX = 1; NY = 4; NZ = 6;", "NX = 24; NY = 16; NZ = 11;"])]))

# ---- what gkbench.py measures: sizes under 2 GB of device memory, a few seconds of gcc -O3 at most
def sizes(keys, rows):
    return [dict(zip(keys.split(), r)) for r in rows]


BENCH = {
    "polybench/jacobi-1d": dict(flags=["-DN={n}", "-DTSTEPS={t}"], case="int n = {n}, tsteps = {t};", label="n={n} t={t}",
                                sizes=sizes("n t", [(1000, 100), (10000, 100), (100000, 100), (1000000, 100), (10000000, 100)])),
    "polybench/jacobi-2d": dict(flags=["-DN={n}", "-DTSTEPS={t}"], case="int n = {n}, tsteps = {t};", label="n={n} t={t}",
                                sizes=sizes("n t", [(32, 50), (64, 50), (128, 50), (256, 50), (512, 50), (1024, 50), (2048, 50), (1300, 500)])),
    "polybench/heat-3d": dict(flags=["-DN={n}", "-DTSTEPS={t}"], case="int n = {n}, tsteps = {t};", label="n={n} t={t}",
                              sizes=sizes("n t", [(10, 20), (16, 20), (32, 20), (64, 20), (120, 20), (200, 20)])),
    "polybench/fdtd-2d": dict(flags=["-DNX={n}", "-DNY={m}", "-DTMAX={t}"], case="int tmax = {t}, nx = {n}, ny = {m};", label="{n}x{m} t={t}",
                              sizes=sizes("n m t", [(32, 32, 50), (64, 64, 50), (128, 128, 50), (256, 256, 50), (512, 512, 50), (1000, 1200, 50), (2048, 2048, 50)])),
    "polybench/adi": dict(flags=["-DN={n}", "-DTSTEPS={t}"], case="int n = {n}, tsteps = {t};", label="n={n} t={t}",
                          sizes=sizes("n t", [(32, 10), (64, 10), (128, 10), (256, 10), (512, 10), (1000, 10), (2000, 10)])),
    "loops/stencil": dict(case="int w = {n}, h = {n};", label="{n}x{n}", reps=6,
                          sizes=sizes("n", [(64,), (128,), (256,), (512,), (1024,), (2048,), (4096,), (8192,)])),
    "loops/saxpy": dict(case="int n = {n}; float a = 0.001f;", label="n={n}", reps=6,
                        sizes=sizes("n", [(10000,), (100000,), (1000000,), (10000000,), (100000000,)])),
    "loops/nbody": dict(case="int n = {n}; double dt = 0.01;", label="n={n}", reps=4,
                        sizes=sizes("n", [(32,), (64,), (128,), (256,), (512,), (1024,), (4096,), (16384,)])),
    "rodinia/hotspot3D": dict(case="int nx = {n}, ny = {n}, nz = 8, numiter = {t}; float Cap = 0.5f, Rx = 1.2f, Ry = 0.9f, Rz = 3.3f, dt = 0.01f;",
                              label="{n}x{n}x8 it={t}", sizes=sizes("n t", [(16, 20), (32, 20), (64, 20), (128, 20), (256, 20), (512, 20), (1024, 20), (512, 100)])),
    "speclike/lbm": dict(case="NX = {x}; NY = {y}; NZ = {z};", label="{x}x{y}x{z}", reps=4,
                         sizes=sizes("x y z", [(8, 8, 8), (16, 16, 16), (32, 32, 32), (64, 64, 64), (100, 96, 90), (160, 96, 90)])),
}
for u in units:
    if u["name"] in BENCH:
        u["bench"] = BENCH[u["name"]]

json.dump(units, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "units.json"), "w"), indent=1)
print(len(units), "units")
