# Compiler faults met while running the experiment (gpucc at hip-port 36a772a)

Not part of the experiment; kept here so they are not lost.

1. **Brace-enclosed string initialisers are dropped** (`brace_str.c`): `static const unsigned char
   buf[3][57] = { { "abc" }, { "..." }, { "" } };` comes out as zeros; gcc prints
   `97 99 0 97 | 113 0 | ...`, gpucc `0 0 0 0 | 0 0 | ...`. Seen as `mbedtls_sha256_self_test()`
   failing (its test vectors are written this way) although every digest is right.
2. **One gpucc process, many files: initialised data lost.** Compiling the 75 files of liblzma
   (xz 5.8.5, the flags of `setup_db.py`) with one `gpucc --outdir d <flags> *.c` gives a
   `fastpos_table.o` whose `.data` is 1 byte instead of 8192 (`lzma_fastpos[]`), without any message;
   the linked `xz` crashes at `-6`. One process per file (`-c`) gives the right object. The other 94
   objects have the same section sizes either way. `LLMRW_BATCH=0` makes the tool compile per file.
3. A per-file build queue of nine agents on one GPU makes a single compile wait 20 s to 7 min; any
   script that puts `timeout` around gpucc counts that wait.
