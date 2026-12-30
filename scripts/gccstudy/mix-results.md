# Instruction-class profiles (scripts/gccstudy/mix.py, period 500,009 instructions)

gpucc = merge-next 9867434; gcc 16.2.1. Estimated executed instructions in millions per class.

| zlib (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 757 | 3573 | 84 | 47 |
| stackop | 0 | 1517 | 11 | 34 |
| regmove | 2215 | 893 | 385 | 251 |
| extend | 350 | 616 | 76 | 78 |
| load/store | 3045 | 3286 | 2267 | 1370 |
| memop | 0 | 0 | 171 | 167 |
| cmp/test | 968 | 197 | 867 | 492 |
| branch | 973 | 813 | 722 | 499 |
| call/ret | 5 | 3 | 1 | 1 |
| lea | 589 | 369 | 191 | 204 |
| arith | 1753 | 1678 | 1147 | 852 |
| vector/fp | 14 | 14 | 13 | 1024 |
| other | 17 | 15 | 15 | 16 |
| total | 10686 | 12973 | 5950 | 5036 |

| zstd (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 1627 | 4115 | 282 | 230 |
| stackop | 9 | 258 | 37 | 33 |
| regmove | 786 | 899 | 114 | 84 |
| extend | 91 | 124 | 81 | 21 |
| load/store | 747 | 859 | 272 | 316 |
| memop | 18 | 0 | 33 | 26 |
| cmp/test | 194 | 139 | 169 | 173 |
| branch | 210 | 194 | 202 | 174 |
| call/ret | 137 | 605 | 11 | 1 |
| lea | 387 | 125 | 72 | 84 |
| arith | 818 | 946 | 460 | 453 |
| vector/fp | 14 | 237 | 78 | 96 |
| other | 42 | 12 | 7 | 10 |
| total | 5079 | 8514 | 1820 | 1700 |

| mbedtls (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 2364 | 3034 | 111 | 1147 |
| stackop | 2 | 227 | 6 | 85 |
| regmove | 1826 | 931 | 801 | 688 |
| extend | 0 | 15 | 0 | 0 |
| load/store | 1007 | 179 | 441 | 46 |
| memop | 2 | 0 | 111 | 0 |
| cmp/test | 41 | 4 | 89 | 4 |
| branch | 50 | 139 | 96 | 9 |
| call/ret | 8 | 11 | 7 | 50 |
| lea | 1030 | 288 | 56 | 111 |
| arith | 4378 | 2570 | 2164 | 1612 |
| vector/fp | 142 | 143 | 139 | 342 |
| other | 106 | 60 | 108 | 23 |
| total | 10956 | 7600 | 4129 | 4118 |

| lua (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 3556 | 5631 | 1175 | 623 |
| stackop | 17 | 501 | 0 | 0 |
| regmove | 1896 | 914 | 548 | 610 |
| extend | 515 | 975 | 346 | 312 |
| load/store | 3718 | 2508 | 1986 | 2041 |
| memop | 17 | 0 | 23 | 30 |
| cmp/test | 1484 | 1077 | 759 | 669 |
| branch | 1932 | 1145 | 918 | 962 |
| call/ret | 53 | 162 | 64 | 77 |
| lea | 640 | 381 | 215 | 331 |
| arith | 3360 | 1379 | 1383 | 1347 |
| vector/fp | 0 | 0 | 0 | 0 |
| other | 42 | 3 | 3 | 2 |
| total | 17230 | 14677 | 7421 | 7003 |

| lua_mix (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 20 | 62 | 13 | 2 |
| stackop | 1 | 10 | 0 | 0 |
| regmove | 18 | 14 | 11 | 6 |
| extend | 10 | 6 | 3 | 1 |
| load/store | 14 | 17 | 15 | 11 |
| memop | 2 | 0 | 3 | 2 |
| cmp/test | 17 | 6 | 9 | 11 |
| branch | 12 | 15 | 10 | 13 |
| call/ret | 14 | 6 | 5 | 2 |
| lea | 11 | 4 | 2 | 2 |
| arith | 18 | 11 | 10 | 9 |
| vector/fp | 0 | 0 | 0 | 0 |
| other | 6 | 3 | 2 | 3 |
| total | 144 | 154 | 83 | 62 |

| sqlite (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 1989 | 4196 | 832 | 672 |
| stackop | 39 | 1957 | 48 | 71 |
| regmove | 670 | 863 | 399 | 409 |
| extend | 448 | 739 | 224 | 84 |
| load/store | 1235 | 1537 | 866 | 911 |
| memop | 85 | 1 | 73 | 61 |
| cmp/test | 730 | 1729 | 655 | 511 |
| branch | 831 | 3623 | 733 | 709 |
| call/ret | 376 | 346 | 232 | 108 |
| lea | 440 | 216 | 260 | 156 |
| arith | 969 | 899 | 409 | 460 |
| vector/fp | 2 | 7 | 94 | 63 |
| other | 469 | 355 | 248 | 322 |
| total | 8281 | 16467 | 5075 | 4536 |

| sqlite_mix (million instructions) | gpucc | gcc-O0 | gcc-O1 | gcc-O3 |
|---|---:|---:|---:|---:|
| stack | 151 | 321 | 58 | 44 |
| stackop | 2 | 120 | 4 | 5 |
| regmove | 55 | 69 | 28 | 27 |
| extend | 36 | 59 | 17 | 8 |
| load/store | 95 | 122 | 59 | 65 |
| memop | 4 | 0 | 5 | 7 |
| cmp/test | 58 | 129 | 50 | 40 |
| branch | 70 | 243 | 58 | 56 |
| call/ret | 26 | 30 | 19 | 8 |
| lea | 31 | 21 | 17 | 13 |
| arith | 77 | 74 | 33 | 30 |
| vector/fp | 7 | 5 | 13 | 12 |
| other | 44 | 36 | 37 | 33 |
| total | 658 | 1229 | 400 | 347 |

