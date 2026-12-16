Retired instructions: 62,860,123

| class | instructions | share |
|---|---:|---:|
| alu | 19,724,011 | 31.4% |
| load | 14,894,462 | 23.7% |
| xqmacc | 14,671,872 | 23.3% |
| branch | 6,639,857 | 10.6% |
| store | 2,975,926 | 4.7% |
| xqmac8 | 1,905,456 | 3.0% |
| xrequant | 949,545 | 1.5% |
| multiply | 598,169 | 1.0% |
| xqmrd | 383,232 | 0.6% |
| jump | 114,224 | 0.2% |
| divide | 3,119 | 0.0% |
| csr | 244 | 0.0% |

| function | instructions | share | load | store | alu | multiply | branch | jump | xqmac8 | xrequant | csr | divide | xqmacc | xqmrd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemm_rows_tiled.isra.0` | 31,600,952 | 50.3% | 28% | 3% | 14% | 0% | 7% | 0% |  | 1% |  | 0% | 46% | 1% |
| `gemm_nt_rows.constprop.0` | 6,751,032 | 10.7% | 24% | 3% | 41% | 0% | 4% | 0% | 28% |  |  |  |  |  |
| `op_softmax_i8` | 5,919,357 | 9.4% | 10% | 3% | 66% | 1% | 20% | 0% |  |  |  | 0% |  |  |
| `op_bmm_i8` | 4,701,592 | 7.5% | 21% | 8% | 49% | 3% | 15% | 0% |  | 3% |  |  |  |  |
| `gather` | 2,926,445 | 4.7% | 16% | 12% | 54% | 0% | 18% | 0% |  |  |  |  |  |  |
| `op_add_i8` | 2,579,919 | 4.1% | 24% | 8% | 53% | 0% | 8% | 0% |  | 7% |  |  |  |  |
| `im2col` | 2,393,748 | 3.8% | 24% | 6% | 45% | 6% | 19% | 0% |  |  |  |  |  |  |
| `main` | 1,883,060 | 3.0% | 20% | 8% | 47% |  | 24% | 0% |  |  |  |  |  |  |
| `op_mul_i8` | 1,267,490 | 2.0% | 13% | 12% | 38% | 12% | 13% | 0% |  | 12% |  |  |  |  |
| `op_sqdiff_i8` | 873,312 | 1.4% | 18% | 9% | 46% | 9% | 9% | 0% |  | 9% |  |  |  |  |
| `op_lut_i8` | 720,581 | 1.1% | 42% | 21% | 32% |  | 5% | 0% |  |  |  |  |  |  |
| `?` | 308,248 | 0.5% |  | 25% | 25% |  | 25% | 25% |  |  |  |  |  |  |
| `flush_line` | 266,561 | 0.4% | 50% | 0% | 0% |  | 50% | 0% |  |  |  |  |  |  |
| `op_requant_i8` | 225,820 | 0.4% | 17% | 17% | 33% |  | 33% | 0% |  |  |  |  |  |  |
| `op_concat_part_i8` | 189,156 | 0.3% | 20% | 20% | 40% | 0% | 20% | 0% |  |  |  |  |  |  |

### Hottest loops

`gemm_rows_tiled.isra.0` 0x80005086-0x800050e8: 23,841,792 instructions (37.9%), 26 instructions per iteration, about 916,992 iterations; xqmacc 16, load 8, alu 1, branch 1
```
80005086      916,992  .insn 4, 0x0085b42b
8000508a      916,992  .insn 4, 0x008533ab
8000508e      916,992  .insn 4, 0x008832ab
80005092      916,992  .insn 4, 0x0088b32b
80005096      916,992  .insn 4, 0x0087bfab
8000509a      916,992  .insn 4, 0x00873f2b
8000509e      916,992  .insn 4, 0x0086beab
800050a2      916,992  .insn 4, 0x00863e2b
800050a6      916,992  .insn 4, 0x57f4200b
800050aa      916,992  .insn 4, 0x57e4208b
800050ae      916,992  .insn 4, 0x57d4210b
800050b2      916,992  .insn 4, 0x57c4218b
800050b6      916,992  .insn 4, 0x57f3a20b
800050ba      916,992  .insn 4, 0x57e3a28b
800050be      916,992  .insn 4, 0x57d3a30b
800050c2      916,992  .insn 4, 0x57c3a38b
800050c6      916,992  .insn 4, 0x57f2a40b
800050ca      916,992  .insn 4, 0x57e2a48b
800050ce      916,992  .insn 4, 0x57d2a50b
800050d2      916,992  .insn 4, 0x57c2a58b
800050d6      916,992  .insn 4, 0x57f3260b
800050da      916,992  .insn 4, 0x57e3268b
800050de      916,992  .insn 4, 0x57d3270b
800050e2      916,992  .insn 4, 0x57c3278b
800050e6      916,992  addiw s3,s3,1
800050e8      916,992  blt s3,s4,80005086 <gemm_rows_tiled.isra.0+0x324>
```
`gemm_nt_rows.constprop.0` 0x80004bfc-0x80004c46: 5,645,376 instructions (9.0%), 24 instructions per iteration, about 235,224 iterations; alu 9, xqmac8 8, load 6, branch 1
```
80004bfc      235,224  addiw s8,s8,1
80004bfe      235,224  .insn 4, 0x0085b8ab
80004c02      235,224  .insn 4, 0x0085382b
80004c06      235,224  .insn 4, 0x00873eab
80004c0a      235,224  .insn 4, 0x0087be2b
80004c0e      235,224  .insn 4, 0x57d8890b
80004c12      235,224  .insn 4, 0x57c8838b
80004c16      235,224  .insn 4, 0x0086b32b
80004c1a      235,224  .insn 4, 0x00863a2b
80004c1e      235,224  .insn 4, 0x56688f8b
80004c22      235,224  .insn 4, 0x57d80e8b
80004c26      235,224  .insn 4, 0x57c80e0b
80004c2a      235,224  .insn 4, 0x5668030b
80004c2e      235,224  .insn 4, 0x5748888b
80004c32      235,224  .insn 4, 0x5748080b
80004c36      235,224  add s6,s6,s2
80004c38      235,224  add s3,s3,t2
80004c3a      235,224  add t5,t5,t6
80004c3c      235,224  add t0,t0,a7
80004c3e      235,224  add s5,s5,t4
80004c40      235,224  add s1,s1,t3
80004c42      235,224  add s7,s7,t1
80004c44      235,224  add s0,s0,a6
80004c46      235,224  blt s8,s9,80004bfc <gemm_nt_rows.constprop.0+0xd4>
```
`gemm_rows_tiled.isra.0` 0x800051c8-0x800051e2: 3,024,384 instructions (4.8%), 8 instructions per iteration, about 378,048 iterations; load 3, alu 3, xrequant 1, branch 1
```
800051c8      378,048  lw s10,0(a1)
800051cc      378,048  lw s4,0(t3)
800051d0      378,048  addi a1,a1,4
800051d2      378,048  addw s4,s4,s10
800051d6      378,048  ld s10,0(t4)
800051da      378,048  .insn 4, 0x57aa1a0b
800051de      378,048  sext.w s10,s4
800051e2      378,048  bge s10,s1,800051e8 <gemm_rows_tiled.isra.0+0x486>
```
`op_bmm_i8` 0x8000551c-0x8000554e: 2,622,264 instructions (4.2%), 17 instructions per iteration, about 154,251 iterations; alu 8, load 5, branch 2, multiply 1, xrequant 1
```
8000551c      154,251  lw t2,0(a6)
80005520      154,251  lw a1,24(s0)
80005522      154,251  lw a2,0(a0)
80005524      154,251  lw t1,44(s0)
80005528      154,251  mulw t2,t2,a1
8000552c      154,251  addw a2,a2,t3
80005530      154,251  addi a0,a0,4
80005532      154,251  mv a1,t1
80005534      154,251  addi a6,a6,4
80005536      154,251  subw a2,a2,t2
8000553a      154,251  .insn 4, 0x5726160b
8000553e      154,251  sext.w t2,a2
80005542      154,251  bge t1,t2,80005548 <op_bmm_i8+0x27e>
80005546      154,248  mv a1,a2
80005548      154,251  lw a2,48(s0)
8000554a      154,251  sext.w t1,a1
8000554e      154,251  bge a2,t1,80005554 <op_bmm_i8+0x28a>
```
`op_softmax_i8` 0x800049fc-0x80004a2a: 1,945,125 instructions (3.1%), 17 instructions per iteration, about 115,836 iterations; alu 13, branch 2, load 2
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
80004a18      115,836  addi a0,a0,-132
80004a1c      115,836  negw a1,a1
80004a20      115,836  add a1,a1,s0
80004a22      115,836  slli a1,a1,0x3
80004a24      115,836  add a1,a1,a0
80004a26      115,836  ld a1,0(a1)
80004a28      115,836  add a5,a5,a1
80004a2a      115,836  bltu a5,a2,800049fc <op_softmax_i8+0x4d6>
```
`gemm_rows_tiled.isra.0` 0x800051f2-0x800051fc: 1,890,240 instructions (3.0%), 5 instructions per iteration, about 378,048 iterations; alu 3, store 1, branch 1
```
800051f2      378,048  sb s4,0(t5)
800051f6      378,048  addi t3,t3,4
800051f8      378,048  addi t4,t4,8
800051fa      378,048  addi t5,t5,1
800051fc      378,048  bne s3,a1,800051c8 <gemm_rows_tiled.isra.0+0x466>
```
`op_add_i8` 0x80002eb4-0x80002edc: 1,702,080 instructions (2.7%), 15 instructions per iteration, about 113,472 iterations; alu 8, load 4, xrequant 1, store 1, branch 1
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
`im2col` 0x80004ad0-0x80004aec: 1,354,752 instructions (2.2%), 9 instructions per iteration, about 150,528 iterations; alu 5, load 2, store 1, branch 1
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
