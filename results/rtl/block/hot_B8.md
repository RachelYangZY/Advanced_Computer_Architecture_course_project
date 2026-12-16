Retired instructions: 57,080,123

| class | instructions | share |
|---|---:|---:|
| xqmacc | 16,591,872 | 29.1% |
| alu | 16,208,159 | 28.4% |
| load | 13,773,536 | 24.1% |
| branch | 5,444,033 | 9.5% |
| store | 2,967,050 | 5.2% |
| xrequant | 949,545 | 1.7% |
| xqmrd | 541,632 | 0.9% |
| multiply | 444,406 | 0.8% |
| jump | 137,609 | 0.2% |
| xqmac8 | 18,912 | 0.0% |
| divide | 3,119 | 0.0% |
| csr | 244 | 0.0% |

| function | instructions | share | load | store | alu | multiply | branch | jump | xqmac8 | xrequant | csr | divide | xqmacc | xqmrd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemm_nt_4rows.constprop.0` | 29,466,112 | 51.6% | 29% | 2% | 7% |  | 4% | 0% |  |  |  |  | 56% | 2% |
| `op_softmax_i8` | 5,919,357 | 10.4% | 10% | 3% | 66% | 1% | 20% | 0% |  |  |  | 0% |  |  |
| `gemm_rows_tiled.isra.0` | 4,650,739 | 8.1% | 25% | 9% | 47% | 0% | 10% | 0% |  | 8% |  | 0% |  |  |
| `op_bmm_i8` | 3,156,094 | 5.5% | 17% | 11% | 54% | 0% | 13% | 0% |  | 5% |  |  |  |  |
| `gather` | 2,926,445 | 5.1% | 16% | 12% | 54% | 0% | 18% | 0% |  |  |  |  |  |  |
| `op_add_i8` | 2,579,919 | 4.5% | 24% | 8% | 53% | 0% | 8% | 0% |  | 7% |  |  |  |  |
| `im2col` | 2,393,748 | 4.2% | 24% | 6% | 45% | 6% | 19% | 0% |  |  |  |  |  |  |
| `main` | 1,883,059 | 3.3% | 20% | 8% | 47% |  | 24% | 0% |  |  |  |  |  |  |
| `op_mul_i8` | 1,267,490 | 2.2% | 13% | 12% | 38% | 12% | 13% | 0% |  | 12% |  |  |  |  |
| `op_sqdiff_i8` | 873,312 | 1.5% | 18% | 9% | 46% | 9% | 9% | 0% |  | 9% |  |  |  |  |
| `op_lut_i8` | 720,581 | 1.3% | 42% | 21% | 32% |  | 5% | 0% |  |  |  |  |  |  |
| `?` | 310,296 | 0.5% |  | 25% | 25% |  | 25% | 25% |  |  |  |  |  |  |
| `flush_line` | 265,145 | 0.5% | 50% | 0% | 0% |  | 50% | 0% |  |  |  |  |  |  |
| `op_requant_i8` | 225,820 | 0.4% | 17% | 17% | 33% |  | 33% | 0% |  |  |  |  |  |  |
| `op_concat_part_i8` | 189,156 | 0.3% | 20% | 20% | 40% | 0% | 20% | 0% |  |  |  |  |  |  |

### Hottest loops

`gemm_nt_4rows.constprop.0` 0x80004bec-0x80004c4e: 26,961,792 instructions (47.2%), 26 instructions per iteration, about 1,036,992 iterations; xqmacc 16, load 8, alu 1, branch 1
```
80004bec    1,036,992  .insn 4, 0x0085b42b
80004bf0    1,036,992  .insn 4, 0x008533ab
80004bf4    1,036,992  .insn 4, 0x008832ab
80004bf8    1,036,992  .insn 4, 0x0088b32b
80004bfc    1,036,992  .insn 4, 0x00873fab
80004c00    1,036,992  .insn 4, 0x0087bf2b
80004c04    1,036,992  .insn 4, 0x0086beab
80004c08    1,036,992  .insn 4, 0x00863e2b
80004c0c    1,036,992  .insn 4, 0x57f4200b
80004c10    1,036,992  .insn 4, 0x57e4208b
80004c14    1,036,992  .insn 4, 0x57d4210b
80004c18    1,036,992  .insn 4, 0x57c4218b
80004c1c    1,036,992  .insn 4, 0x57f3a20b
80004c20    1,036,992  .insn 4, 0x57e3a28b
80004c24    1,036,992  .insn 4, 0x57d3a30b
80004c28    1,036,992  .insn 4, 0x57c3a38b
80004c2c    1,036,992  .insn 4, 0x57f2a40b
80004c30    1,036,992  .insn 4, 0x57e2a48b
80004c34    1,036,992  .insn 4, 0x57d2a50b
80004c38    1,036,992  .insn 4, 0x57c2a58b
80004c3c    1,036,992  .insn 4, 0x57f3260b
80004c40    1,036,992  .insn 4, 0x57e3268b
80004c44    1,036,992  .insn 4, 0x57d3270b
80004c48    1,036,992  .insn 4, 0x57c3278b
80004c4c    1,036,992  addiw s3,s3,1
80004c4e    1,036,992  blt s3,s2,80004bec <gemm_nt_4rows.constprop.0+0xc4>
```
`gemm_rows_tiled.isra.0` 0x8000524e-0x8000526c: 4,158,528 instructions (7.3%), 11 instructions per iteration, about 378,048 iterations; alu 5, load 3, xrequant 1, store 1, branch 1
```
8000524e      378,048  lw t6,0(a3)
80005252      378,048  lw a5,0(a1)
80005254      378,048  ld a7,0(a0)
80005258      378,048  addi a3,a3,4
8000525a      378,048  addw a5,a5,t6
8000525e      378,048  .insn 4, 0x5717978b
80005262      378,048  sb a5,0(a6)
80005266      378,048  addi a1,a1,4
80005268      378,048  addi a0,a0,8
8000526a      378,048  addi a6,a6,1
8000526c      378,048  bne t1,a3,8000524e <gemm_rows_tiled.isra.0+0x300>
```
`op_softmax_i8` 0x800049fc-0x80004a2a: 1,945,125 instructions (3.4%), 17 instructions per iteration, about 115,836 iterations; alu 13, branch 2, load 2
```
800049fc      112,395  srl a1,a5,a7
80004a00      112,395  andi a1,a1,1
80004a02      112,395  add a5,a5,t1
80004a04      112,395  add a5,a5,a1
80004a06      112,395  addi t4,t4,1
80004a08      112,395  and a5,a5,t5
80004a0c      112,395  beq t6,t4,80004a5a <op_softmax_i8+0x534>
80004a10      115,836  lb a1,0(t4)
80004a14      115,836  auipc a0,0x12a
80004a18      115,836  addi a0,a0,956
80004a1c      115,836  negw a1,a1
80004a20      115,836  add a1,a1,s0
80004a22      115,836  slli a1,a1,0x3
80004a24      115,836  add a1,a1,a0
80004a26      115,836  ld a1,0(a1)
80004a28      115,836  add a5,a5,a1
80004a2a      115,836  bltu a5,a2,800049fc <op_softmax_i8+0x4d6>
```
`op_add_i8` 0x80002eb4-0x80002edc: 1,702,080 instructions (3.0%), 15 instructions per iteration, about 113,472 iterations; alu 8, load 4, xrequant 1, store 1, branch 1
```
80002eb4      113,472  lb a1,0(a3)
80002eb8      113,472  lb a5,0(a2)
80002ebc      113,472  addi a4,a4,1
80002ebe      113,472  slli a1,a1,0x2
80002ec0      113,472  slli a5,a5,0x2
80002ec2      113,472  add a1,a1,s8
80002ec4      113,472  add a5,a5,s8
80002ec6      113,472  lw a1,1536(a1)
80002eca      113,472  lw a5,512(a5)
80002ece      113,472  add a3,a3,s4
80002ed0      113,472  add a2,a2,s7
80002ed2      113,472  addw a5,a5,a1
80002ed4      113,472  .insn 4, 0x5727978b
80002ed8      113,472  sb a5,-1(a4)
80002edc      113,472  bne s1,a4,80002eb4 <op_add_i8+0x422>
```
`gemm_nt_4rows.constprop.0` 0x80004c52-0x80004cf2: 1,591,044 instructions (2.8%), 47 instructions per iteration, about 33,852 iterations; xqmrd 16, store 16, alu 13, load 1, branch 1
```
80004c52       33,852  ld s0,8(sp)
80004c54       33,852  mv t4,s4
80004c56       33,852  mv t2,s11
80004c58       33,852  mv t0,s10
80004c5a       33,852  mv t6,s9
80004c5c       33,852  mv t5,s8
80004c5e       33,852  mv t3,s6
80004c60       33,852  mv s4,s7
80004c62       33,852  .insn 4, 0x5600378b
80004c66       33,852  sw a5,0(t5)
80004c6a       33,852  .insn 4, 0x5600b78b
80004c6e       33,852  sw a5,4(t5)
80004c72       33,852  .insn 4, 0x5601378b
80004c76       33,852  sw a5,8(t5)
80004c7a       33,852  .insn 4, 0x5601b78b
80004c7e       33,852  sw a5,12(t5)
80004c82       33,852  .insn 4, 0x5602378b
80004c86       33,852  sw a5,0(t6)
80004c8a       33,852  .insn 4, 0x5602b78b
80004c8e       33,852  sw a5,4(t6)
80004c92       33,852  .insn 4, 0x5603378b
80004c96       33,852  sw a5,8(t6)
80004c9a       33,852  .insn 4, 0x5603b78b
80004c9e       33,852  sw a5,12(t6)
80004ca2       33,852  .insn 4, 0x5604378b
80004ca6       33,852  sw a5,0(t0)
80004caa       33,852  .insn 4, 0x5604b78b
80004cae       33,852  sw a5,4(t0)
80004cb2       33,852  .insn 4, 0x5605378b
80004cb6       33,852  sw a5,8(t0)
80004cba       33,852  .insn 4, 0x5605b78b
80004cbe       33,852  sw a5,12(t0)
80004cc2       33,852  .insn 4, 0x5606378b
80004cc6       33,852  sw a5,0(t2)
80004cca       33,852  .insn 4, 0x5606b78b
80004cce       33,852  sw a5,4(t2)
80004cd2       33,852  .insn 4, 0x5607378b
80004cd6       33,852  sw a5,8(t2)
80004cda       33,852  .insn 4, 0x5607b78b
80004cde       33,852  sw a5,12(t2)
80004ce2       33,852  addi t5,t5,16
80004ce4       33,852  add a4,s0,t3
80004ce8       33,852  add a5,s0,t4
80004cec       33,852  addi t6,t6,16
80004cee       33,852  addi t0,t0,16
80004cf0       33,852  addi t2,t2,16
80004cf2       33,852  bne t5,s4,80004bc2 <gemm_nt_4rows.constprop.0+0x9a>
```
`op_bmm_i8` 0x8000593e-0x8000595a: 1,542,510 instructions (2.7%), 10 instructions per iteration, about 154,251 iterations; alu 5, load 2, xrequant 1, store 1, branch 1
```
8000593e      154,251  lw t4,0(a5)
80005942      154,251  lw a3,0(a2)
80005944      154,251  addi a5,a5,4
80005946      154,251  addi a2,a2,4
80005948      154,251  addw a3,a3,t4
8000594c      154,251  addw a3,a3,t3
80005950      154,251  .insn 4, 0x5766968b
80005954      154,251  sb a3,0(a1)
80005958      154,251  addi a1,a1,1
8000595a      154,251  bne a6,a5,8000593e <op_bmm_i8+0x620>
```
`im2col` 0x80004ad0-0x80004aec: 1,354,752 instructions (2.4%), 9 instructions per iteration, about 150,528 iterations; alu 5, load 2, store 1, branch 1
```
80004ad0      150,528  add a6,a7,a5
80004ad4      150,528  add a6,a6,a1
80004ad6      150,528  lb t1,0(a6)
80004ada      150,528  add a6,a4,a5
80004ade      150,528  addi a5,a5,1
80004ae0      150,528  sb t1,0(a6)
80004ae4      150,528  lw a6,48(a0)
80004ae8      150,528  sext.w t1,a5
80004aec      150,528  blt t1,a6,80004ad0 <im2col+0x64>
```
`op_softmax_i8` 0x80004680-0x8000469e: 1,273,101 instructions (2.2%), 11 instructions per iteration, about 116,427 iterations; alu 7, branch 3, load 1
```
80004680      116,427  lb a0,0(a2)
80004684      116,427  mv a5,a0
80004686      116,427  mv a6,a0
80004688      116,427  bge a0,s0,8000468e <op_softmax_i8+0x168>
8000468c      112,906  mv a6,s0
8000468e      116,427  sext.w s0,a6
80004692      116,427  bge s10,a0,80004698 <op_softmax_i8+0x172>
80004696      112,352  mv a5,s10
80004698      116,427  addi a2,a2,1
8000469a      116,427  sext.w s10,a5
8000469e      116,427  bne s1,a2,80004680 <op_softmax_i8+0x15a>
```
