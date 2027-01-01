"""The hand-labelled set: the 150 functions with the most time in real programs (LLVM's suites, Rodinia, lbm; no PolyBench, no TSVC). Labelled by
reading, before any rule was tried. What the letters mean, for the computation in the function with the loops around it:
  y  independent or orderable with the source's bits, and the GPU would win at some size;   . no
  i  an item: the body of a phase that lies in a caller (not counted);   m  would be y, but exp, atan, sin.. must have the C library's last bit
GAIN: seconds this run would save if the phase moved whole, start-up paid. Against gpucc's own code for IRSmk (measured by hand), hotspot3D (measured), lbm, bmm and dt;
the others are estimates against gcc -O3, from kinds.hip."""
Y = {  # (program, function): (kind, gain)
 ("rodinia/heartwall", "kernel"): ("independent items", 9.5), ("SciMark2_C_scimark2", "SOR_execute"): ("wavefront", 0), ("mafft_pairlocalalign", "L__align11"): ("dynamic programming, independent pairs", 4.0),
 ("mafft_pairlocalalign", "G__align11_noalign"): ("dynamic programming, independent pairs", 2.8), ("ASC_Sequoia_IRSmk", "rmatmult3"): ("stencil, rounds in the caller", 1.9), ("SciMark2_C_scimark2", "SparseCompRow_matmult"): ("sparse rows", 0),
 ("SciMark2_C_scimark2", "FFT_transform_internal"): ("FFT", 0), ("speclike/lbm", "step"): ("stencil, rounds in the caller", 1.9), ("SciMark2_C_scimark2", "LU_factor"): ("dense algebra", 0), ("VersaBench_bmm", "mm_inner"): ("dense algebra, blocked", 0),
 ("S_Misc_dt", "double_array_divs_variable"): ("map, rounds", 0.2), ("ASC_Sequoia_AMGmk", "hypre_CSRMatrixMatvec"): ("sparse rows, rounds in the caller", 0.5), ("NPB_serial_is", "rank"): ("histogram", 0.4), ("S_Misc_ffbench", "fourn"): ("FFT", 0.4),
 ("rodinia/hotspot3D", "computeTempCPU"): ("stencil, rounds", 0.5), ("rodinia/hotspot3D", "computeTempOMP"): ("stencil, rounds", 0.35), ("S_Misc_oourafft", "cftmdl"): ("FFT", 0), ("S_Misc_oourafft", "cft1st"): ("FFT", 0), ("S_Shootout_matrix", "mmult"): ("dense algebra", 0),
 ("rodinia/leukocyte", "ellipsematching"): ("independent items", 0.1), ("rodinia/lud", "lud_omp"): ("dense algebra, blocked", 0.35), ("Rodinia_srad", "srad_kernel"): ("stencil, rounds", 0.1), ("rodinia/srad_v1", "main"): ("stencil, rounds", 0.07),
 ("S_Misc_himenobmtxpa", "jacobi"): ("stencil, rounds", 0), ("S_Misc_mandel_2", "main"): ("independent trials", 0.2), ("S_Misc_perlin", "main"): ("heavy map, sum in order", 1.0)}
ITEMS = {"euclid_dist_2", "find_nearest_point", "daxpy", "grad", "lerp", "noise", "binary_search", "calculate_micro_xs", "grid_search"} | {("S_Misc_mandel_2", "loop")}
LIBM = {"kernel_cpu", "MGVF", "heaviside", "planetpv", "bpnn_train_kernel"}


def label(prog, fn):
    if (prog, fn) in Y: return "y"
    return "i" if fn in ITEMS or (prog, fn) in ITEMS else "m" if fn in LIBM else "."
