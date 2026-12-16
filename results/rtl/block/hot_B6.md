Retired instructions: 84,265,123

| class | instructions | share |
|---|---:|---:|
| alu | 36,439,731 | 43.2% |
| load | 18,918,189 | 22.5% |
| xqmac8 | 16,466,736 | 19.5% |
| branch | 7,659,152 | 9.1% |
| store | 3,118,192 | 3.7% |
| xrequant | 949,545 | 1.1% |
| multiply | 580,665 | 0.7% |
| jump | 129,528 | 0.2% |
| divide | 3,135 | 0.0% |
| csr | 244 | 0.0% |

| function | instructions | share | load | store | alu | multiply | branch | jump | xqmac8 | xrequant | csr | divide | xqmacc | xqmrd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemm_nt_rows.constprop.0` | 53,659,912 | 63.7% | 25% | 2% | 39% | 0% | 4% | 0% | 31% |  |  |  |  |  |
| `gemm_rows_tiled.isra.0` | 6,108,778 | 7.2% | 20% | 6% | 48% | 0% | 20% | 0% |  | 6% |  | 0% |  |  |
| `op_softmax_i8` | 5,919,357 | 7.0% | 10% | 3% | 66% | 1% | 20% | 0% |  |  |  | 0% |  |  |
| `op_bmm_i8` | 4,701,592 | 5.6% | 21% | 8% | 49% | 3% | 15% | 0% |  | 3% |  |  |  |  |
| `gather` | 2,926,445 | 3.5% | 16% | 12% | 54% | 0% | 18% | 0% |  |  |  |  |  |  |
| `op_add_i8` | 2,579,919 | 3.1% | 24% | 8% | 53% | 0% | 8% | 0% |  | 7% |  |  |  |  |
| `im2col` | 2,393,748 | 2.8% | 24% | 6% | 45% | 6% | 19% | 0% |  |  |  |  |  |  |
| `main` | 1,883,060 | 2.2% | 20% | 8% | 47% |  | 24% | 0% |  |  |  |  |  |  |
| `op_mul_i8` | 1,267,490 | 1.5% | 13% | 12% | 38% | 12% | 13% | 0% |  | 12% |  |  |  |  |
| `op_sqdiff_i8` | 873,312 | 1.0% | 18% | 9% | 46% | 9% | 9% | 0% |  | 9% |  |  |  |  |
| `op_lut_i8` | 720,581 | 0.9% | 42% | 21% | 32% |  | 5% | 0% |  |  |  |  |  |  |
| `?` | 300,056 | 0.4% |  | 25% | 25% |  | 25% | 25% |  |  |  |  |  |  |
| `flush_line` | 262,911 | 0.3% | 50% | 0% | 0% |  | 50% | 0% |  |  |  |  |  |  |
| `op_requant_i8` | 225,820 | 0.3% | 17% | 17% | 33% |  | 33% | 0% |  |  |  |  |  |  |
| `op_concat_part_i8` | 189,156 | 0.2% | 20% | 20% | 40% | 0% | 20% | 0% |  |  |  |  |  |  |

### Hottest loops

`gemm_nt_rows.constprop.0` 0x80004bfc-0x80004c46: 49,329,216 instructions (58.5%), 24 instructions per iteration, about 2,055,384 iterations; alu 9, xqmac8 8, load 6, branch 1
```
80004bfc    2,055,384  addiw s8,s8,1
80004bfe    2,055,384  .insn 4, 0x0085b8ab
80004c02    2,055,384  .insn 4, 0x0085382b
80004c06    2,055,384  .insn 4, 0x00873eab
80004c0a    2,055,384  .insn 4, 0x0087be2b
80004c0e    2,055,384  .insn 4, 0x57d8890b
80004c12    2,055,384  .insn 4, 0x57c8838b
80004c16    2,055,384  .insn 4, 0x0086b32b
80004c1a    2,055,384  .insn 4, 0x00863a2b
80004c1e    2,055,384  .insn 4, 0x56688f8b
80004c22    2,055,384  .insn 4, 0x57d80e8b
80004c26    2,055,384  .insn 4, 0x57c80e0b
80004c2a    2,055,384  .insn 4, 0x5668030b
80004c2e    2,055,384  .insn 4, 0x5748888b
80004c32    2,055,384  .insn 4, 0x5748080b
80004c36    2,055,384  add s6,s6,s2
80004c38    2,055,384  add s3,s3,t2
80004c3a    2,055,384  add t5,t5,t6
80004c3c    2,055,384  add t0,t0,a7
80004c3e    2,055,384  add s5,s5,t4
80004c40    2,055,384  add s1,s1,t3
80004c42    2,055,384  add s7,s7,t1
80004c44    2,055,384  add s0,s0,a6
80004c46    2,055,384  blt s8,s9,80004bfc <gemm_nt_rows.constprop.0+0xd4>
```
`gemm_rows_tiled.isra.0` 0x80004e82-0x80004e9a: 3,024,384 instructions (3.6%), 8 instructions per iteration, about 378,048 iterations; load 3, alu 3, xrequant 1, branch 1
```
80004e82      378,048  lw t1,0(a4)
80004e86      378,048  lw a5,0(a2)
80004e88      378,048  ld a6,0(a1)
80004e8c      378,048  addi a4,a4,4
80004e8e      378,048  addw a5,a5,t1
80004e92      378,048  .insn 4, 0x5707978b
80004e96      378,048  sext.w a6,a5
80004e9a      378,048  bge a6,s0,80004ea0 <gemm_rows_tiled.isra.0+0x13e>
```
`op_bmm_i8` 0x8000521e-0x80005250: 2,622,264 instructions (3.1%), 17 instructions per iteration, about 154,251 iterations; alu 8, load 5, branch 2, multiply 1, xrequant 1
```
8000521e      154,251  lw t2,0(a6)
80005222      154,251  lw a1,24(s0)
80005224      154,251  lw a2,0(a0)
80005226      154,251  lw t1,44(s0)
8000522a      154,251  mulw t2,t2,a1
8000522e      154,251  addw a2,a2,t3
80005232      154,251  addi a0,a0,4
80005234      154,251  mv a1,t1
80005236      154,251  addi a6,a6,4
80005238      154,251  subw a2,a2,t2
8000523c      154,251  .insn 4, 0x5726160b
80005240      154,251  sext.w t2,a2
80005244      154,251  bge t1,t2,8000524a <op_bmm_i8+0x27e>
80005248      154,248  mv a1,a2
8000524a      154,251  lw a2,48(s0)
8000524c      154,251  sext.w t1,a1
80005250      154,251  bge a2,t1,80005256 <op_bmm_i8+0x28a>
```
`op_softmax_i8` 0x800049fc-0x80004a2a: 1,945,125 instructions (2.3%), 17 instructions per iteration, about 115,836 iterations; alu 13, branch 2, load 2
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
80004a18      115,836  addi a0,a0,-900
80004a1c      115,836  negw a1,a1
80004a20      115,836  add a1,a1,s0
80004a22      115,836  slli a1,a1,0x3
80004a24      115,836  add a1,a1,a0
80004a26      115,836  ld a1,0(a1)
80004a28      115,836  add a5,a5,a1
80004a2a      115,836  bltu a5,a2,800049fc <op_softmax_i8+0x4d6>
```
`gemm_nt_rows.constprop.0` 0x80004c4a-0x80004ca0: 1,931,517 instructions (2.3%), 29 instructions per iteration, about 66,777 iterations; alu 16, load 7, store 4, branch 2
```
80004c4a       66,777  ld t1,0(sp)
80004c4c       66,777  ld s4,8(sp)
80004c4e       66,777  ld t3,16(sp)
80004c50       66,777  ld a7,24(sp)
80004c52       66,777  ld t4,32(sp)
80004c54       66,777  slli t2,s3,0x20
80004c58       66,777  and t6,s6,s10
80004c5c       66,777  slli t0,t0,0x20
80004c5e       66,777  and t5,t5,s10
80004c62       66,777  or t6,t6,t2
80004c66       66,777  or t5,t5,t0
80004c6a       66,777  ld a5,40(sp)
80004c6c       66,777  sd t6,0(t1)
80004c70       66,777  sd t5,8(t1)
80004c74       66,777  beqz a5,80004c92 <gemm_nt_rows.constprop.0+0x16a>
80004c76       66,150  slli s1,s1,0x20
80004c78       66,150  and s5,s5,s10
80004c7c       66,150  slli s0,s0,0x20
80004c7e       66,150  and s7,s7,s10
80004c82       66,150  or s5,s5,s1
80004c86       66,150  or s7,s7,s0
80004c8a       66,150  sd s5,0(s4)
80004c8e       66,150  sd s7,8(s4)
80004c92       66,777  ld a3,56(sp)
80004c94       66,777  addi t1,t1,16
80004c96       66,777  add a4,t3,a7
80004c9a       66,777  add a5,t3,t4
80004c9e       66,777  addi s4,s4,16
80004ca0       66,777  bne t1,a3,80004bc6 <gemm_nt_rows.constprop.0+0x9e>
```
`gemm_rows_tiled.isra.0` 0x80004eaa-0x80004eb4: 1,890,240 instructions (2.2%), 5 instructions per iteration, about 378,048 iterations; alu 3, store 1, branch 1
```
80004eaa      378,048  sb a5,0(a0)
80004eae      378,048  addi a2,a2,4
80004eb0      378,048  addi a1,a1,8
80004eb2      378,048  addi a0,a0,1
80004eb4      378,048  bne a3,a4,80004e82 <gemm_rows_tiled.isra.0+0x120>
```
`op_add_i8` 0x80002eb4-0x80002edc: 1,702,080 instructions (2.0%), 15 instructions per iteration, about 113,472 iterations; alu 8, load 4, xrequant 1, store 1, branch 1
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
`gemm_nt_rows.constprop.0` 0x80004bc6-0x80004bfa: 1,602,648 instructions (1.9%), 24 instructions per iteration, about 66,777 iterations; alu 15, store 5, load 3, branch 1
```
80004bc6       66,777  ld a1,48(sp)
80004bc8       66,777  add a7,a4,t3
80004bcc       66,777  add t4,a5,t3
80004bd0       66,777  mv a3,a7
80004bd2       66,777  mv a2,t4
80004bd4       66,777  bge s11,a1,80004d42 <gemm_nt_rows.constprop.0+0x21a>
80004bd8       66,777  ld a0,72(sp)
80004bda       66,777  ld a1,64(sp)
80004bdc       66,777  li t2,0
80004bde       66,777  li t6,0
80004be0       66,777  li s8,0
80004be2       66,777  li s0,0
80004be4       66,777  li s7,0
80004be6       66,777  li s1,0
80004be8       66,777  li s5,0
80004bea       66,777  li t0,0
80004bec       66,777  li t5,0
80004bee       66,777  sd t1,0(sp)
80004bf0       66,777  mv s6,t6
80004bf2       66,777  mv s3,t2
80004bf4       66,777  sd s4,8(sp)
80004bf6       66,777  sd t3,16(sp)
80004bf8       66,777  sd a7,24(sp)
80004bfa       66,777  sd t4,32(sp)
```
