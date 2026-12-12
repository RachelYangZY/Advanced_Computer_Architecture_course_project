#!/usr/bin/env python3
"""Build docs/flow/project_flow.html: one self-contained page with
  (1) the whole-project pipeline, (2) the DeiT-Tiny data flow with per-block function + instruction breakdown,
  (3) the step-by-step command walkthrough (generate C -> build -> run on Spike).
Data: results/model/op_mix.json (stem + block 0, per op), results/model/{B0,B1,X1}.log (all ops, totals),
results/model/instr_mix.md (exact whole-model class totals).
usage: python tools/analysis/make_flow_html.py [OUT.html]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from plot_model_map import BLOCK, STEM, parse_mix_table  # noqa: E402

CFGS = ["B0", "B1", "X1"]
CLS = ["load", "store", "alu", "multiply", "branch", "jump", "xqmac8", "xrequant", "csr", "divide"]
PROF = re.compile(r"^PROF op=(\d+) kind=(\S+) macs=(\d+) instret=(\d+)")

ROLE = {  # stage name -> (what it does, shape)
    "Patch embed: transpose, conv 16x16/16": ("Layout change NCHW->NHWC, then a 16x16 stride-16 convolution that turns the image into 196 patch vectors of 192 values. Lowered to im2col + GEMM.", "224x224x3 -> 14x14x192"),
    "CLS token + positional embedding": ("Quantize the CLS token, concatenate it in front of the 196 patches, add the learned positional embedding (int8 add with rescale).", "196x192 -> 197x192"),
    "LayerNorm 1: mean / variance": ("Per-token mean, then squared difference and mean again (variance). Integer MEAN uses TFLite's single/double rounding rule.", "197x192 -> 197x1"),
    "LayerNorm 1: 1/sqrt(var+eps)": ("Add epsilon, RSQRT through a 256-entry lookup table, small MUL/SUB for the scale and shift terms.", "197x1"),
    "LayerNorm 1: normalize, gamma, beta": ("(x - mean) * rstd * gamma + beta as int8 MUL and ADD with fixed-point rescale.", "197x192"),
    "QKV projection (197x192 -> 576)": ("Fully connected: one GEMM, 192-long dot products, then requantize every output (xrequant in X1).", "197x192 x 192x576"),
    "Split heads: transpose, slice q/k/v": ("Reshape to 3 heads of 64 and slice the 576 channels into Q, K, V. Pure data movement.", "197x576 -> 3 x 197x64 (x3)"),
    "Scale q, k; transpose k": ("Fold the 1/sqrt(d) attention scale into int8 MULs, transpose K for the next batch matmul.", "3x197x64"),
    "Scores  Q x K^T  (3 heads)": ("Batch matmul, 3 heads, 64-long dot products; operands packed so xqmac8 can stream them; requantized.", "3 x (197x64 x 64x197)"),
    "Softmax (197x197, 3 heads)": ("Integer softmax: max, exp table in Q31, sum, reciprocal, scale to int8 (no floating point).", "3x197x197"),
    "Context  P x V  (3 heads)": ("Batch matmul of attention probabilities with V; reduction length 197 is padded to a multiple of 8 for xqmac8.", "3 x (197x197 x 197x64)"),
    "Merge heads: transpose": ("Transpose/reshape the 3 heads back into 197x192.", "3x197x64 -> 197x192"),
    "Output projection (192 -> 192)": ("Fully connected projection of the attention output, requantized.", "197x192 x 192x192"),
    "Residual add 1": ("int8 ADD of block input and attention output, with TFLite half-away rounding.", "197x192"),
    "LayerNorm 2: mean / variance": ("Same as LayerNorm 1, on the residual stream.", "197x192 -> 197x1"),
    "LayerNorm 2: 1/sqrt(var+eps)": ("Same as LayerNorm 1 (lookup-table RSQRT).", "197x1"),
    "LayerNorm 2: normalize, gamma, beta": ("Same as LayerNorm 1.", "197x192"),
    "MLP fc1 (192 -> 768)": ("Fully connected expansion; the biggest GEMM of the block.", "197x192 x 192x768"),
    "GELU": ("GELU as a 256-entry int8 lookup table.", "197x768"),
    "MLP fc2 (768 -> 192)": ("Fully connected contraction, 768-long dot products (96 xqmac8 per output).", "197x768 x 768x192"),
    "Residual add 2": ("int8 ADD closing the block; output feeds the next block.", "197x192"),
}


def tail(cfg: str) -> dict:
    ops = {}
    for line in Path(f"results/model/{cfg}.log").read_text(errors="replace").splitlines():
        if m := PROF.match(line):
            ops[int(m[1])] = int(m[4])
    return {"final_norm": sum(ops[i] for i in range(632, 646)), "cls": ops[646], "head": ops[647],
            "total": sum(ops.values())}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/flow/project_flow.html")
    data = json.loads(Path("results/model/op_mix.json").read_text())
    stages = []
    for grp, stg in (("stem", STEM), ("block", BLOCK)):
        for name, lo, hi, tfl, cfn in stg:
            s = {"name": name, "group": grp, "ops": f"{lo}" if lo == hi else f"{lo}-{hi}", "tfl": tfl, "cfn": cfn,
                 "what": ROLE[name][0], "shape": ROLE[name][1], "cfg": {}}
            for c in CFGS:
                sel = [o for o in data["cfgs"][c]["ops"] if lo <= o["op"] <= hi]
                mix = dict.fromkeys(CLS, 0)
                for o in sel:
                    for k, v in o["mix"].items():
                        mix[k] += v
                s["cfg"][c] = {"total": sum(o["instret"] for o in sel), "mix": mix}
            stages.append(s)
    whole = parse_mix_table("results/model/instr_mix.md")
    payload = {"stages": stages, "tail": {c: tail(c) for c in CFGS}, "whole": whole}
    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("wrote", out.resolve())


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>DeiT-Tiny on RV64IMC + xqmac8/xrequant: project flow</title>
<style>
*{box-sizing:border-box} body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f6fa;color:#1c2430}
header{background:#1c2b45;color:#fff;padding:14px 24px} header h1{margin:0;font-size:20px} header p{margin:4px 0 0;font-size:13px;color:#b9c7e0}
nav{display:flex;gap:4px;background:#243652;padding:0 16px;position:sticky;top:0;z-index:5}
nav button{background:none;border:0;color:#cdd8ec;padding:12px 18px;font-size:14px;cursor:pointer;border-bottom:3px solid transparent}
nav button.on{color:#fff;border-bottom-color:#ffb020;font-weight:600}
main{padding:20px 24px;max-width:1280px;margin:auto} .tab{display:none} .tab.on{display:block}
.arrow{text-align:center;color:#6a7a96;font-size:22px;line-height:22px;margin:2px 0} .arrow small{font-size:11px;display:block;color:#6a7a96}
.box{background:#fff;border:1px solid #cdd6e6;border-left:6px solid #4a78c8;border-radius:8px;padding:10px 14px;margin:0 auto;max-width:1040px}
.box h3{margin:0 0 4px;font-size:15px} .box .meta{font-size:12px;color:#506080} .box p{margin:4px 0;font-size:13px}
.box.done{border-left-color:#2e9e5b} .box.todo{border-left-color:#b0b8c8;background:#f9fafc} .tag{font-size:11px;padding:1px 7px;border-radius:9px;margin-left:6px;color:#fff}
.tag.done{background:#2e9e5b}.tag.todo{background:#8892a6}
code,pre{font-family:Consolas,monospace} code{background:#eef1f7;padding:1px 5px;border-radius:3px;font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px} .kv{font-size:12px;color:#34425c}
.ctl{display:flex;gap:18px;align-items:center;margin-bottom:14px;flex-wrap:wrap;background:#fff;border:1px solid #cdd6e6;border-radius:8px;padding:10px 14px}
.ctl label{font-size:13px} .seg button{border:1px solid #9aa9c4;background:#fff;padding:5px 12px;cursor:pointer;font-size:13px}
.seg button.on{background:#1c2b45;color:#fff} .seg button:first-child{border-radius:6px 0 0 6px}.seg button:last-child{border-radius:0 6px 6px 0}
.io{background:#fff7e0;border:2px solid #e0a800;border-radius:10px;padding:10px 14px;max-width:1040px;margin:0 auto;font-size:14px}
.blockwrap{border:2px dashed #4a78c8;border-radius:12px;padding:10px 14px 14px;margin:6px auto;max-width:1100px;background:#eaf0fb}
.blockwrap>.cap{font-weight:700;color:#2a4b86;margin-bottom:6px;font-size:14px}
.stage{display:grid;grid-template-columns:280px 1fr;gap:12px;background:#fff;border:1px solid #cdd6e6;border-radius:8px;padding:9px 12px}
.stage.stem{border-left:6px solid #e0a800}.stage.gemm{border-left:6px solid #d62728}.stage.norm{border-left:6px solid #8a6bbf}.stage.ew{border-left:6px solid #7f8c8d}
.stage h4{margin:0 0 3px;font-size:14px}.stage .ops{font-size:11px;color:#506080}.stage .fn{font-family:Consolas,monospace;font-size:11.5px;background:#e9f7ef;border:1px solid #9bd3b2;border-radius:4px;padding:2px 6px;display:inline-block;margin-top:4px}
.stage .what{font-size:12px;color:#34425c;margin:0 0 5px}.tot{font-size:13px;margin:2px 0 5px}.tot b{font-size:15px}
.chips{display:flex;flex-wrap:wrap;gap:5px}.chip{font-size:11.5px;padding:2px 7px;border-radius:5px;background:#eef1f7;border:1px solid #d3dae8;font-family:Consolas,monospace}
.chip.x1{background:#fde4e4;border-color:#e6a0a0;font-weight:700}.chip.xr{background:#ffe9cf;border-color:#f0b878;font-weight:700}
.chip i{font-style:normal;color:#6a7a96}
.summary{background:#fff;border:1px solid #cdd6e6;border-radius:8px;padding:12px 16px;max-width:1100px;margin:10px auto;font-size:13px}
table{border-collapse:collapse;font-size:12px;width:100%} th,td{border:1px solid #d3dae8;padding:4px 8px;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#eef1f7}
.step{background:#fff;border:1px solid #cdd6e6;border-radius:8px;margin:0 auto 14px;max-width:1040px}
.step>h3{margin:0;padding:10px 14px;font-size:15px;border-bottom:1px solid #e1e6f0;background:#f1f4fa;border-radius:8px 8px 0 0}
.step .body{padding:10px 14px;font-size:13px} .step .body p{margin:5px 0}
pre{background:#0f1a2b;color:#d8e6ff;padding:10px 12px;border-radius:6px;overflow:auto;font-size:12.5px;margin:6px 0;position:relative;white-space:pre}
.cp{position:absolute;right:6px;top:6px;font-size:11px;background:#31466b;color:#fff;border:0;border-radius:4px;padding:2px 8px;cursor:pointer}
.out{background:#16251b;color:#b8f0c8} .note{font-size:12px;color:#506080}
.legend{display:flex;gap:12px;font-size:12px;margin:6px auto;max-width:1040px;flex-wrap:wrap}.legend span{display:inline-flex;align-items:center;gap:4px}.legend i{width:12px;height:12px;display:inline-block;border-radius:2px}
</style></head><body>
<header><h1>Quantized DeiT-Tiny on bare-metal RV64IMC with xqmac8 + xrequant</h1>
<p>Everything built so far: model export, TFLite-to-C generator, B0/B1/X1 kernels, custom instructions, Spike verification and measurements.</p></header>
<nav><button data-t="t1" class="on">1. Whole-project flow</button><button data-t="t2">2. Neural-network data flow</button><button data-t="t3">3. Run it: commands</button></nav>
<main>

<section id="t1" class="tab on">
<div class="box done"><h3>1. Source model <span class="tag done">done</span></h3><p>DeiT-Tiny (patch 16, 224x224), 5.7 M parameters, 1.25 GMAC per image. FP32 weights from a safetensors file (access-restricted, not committed).</p>
<div class="meta"><code>tools/model/inspect_safetensors.py</code> <code>tools/model/run_deit_reference.py</code> (FP32 reference, host only)</div></div>
<div class="arrow">&#8595;<small>quantize to W8A8</small></div>
<div class="box done"><h3>2. W8A8 export <span class="tag done">done</span></h3><p>LiteRT / AI Edge Quantizer export, weights and activations int8. Pilot calibrated on one image, so accuracy is not representative; real calibration is still to do (phase 6).</p>
<div class="meta"><code>tools/model/export_deit_w8a8.py</code> &rarr; <code>models/deit_tiny_patch16_224/deit_tiny_w8a8_pilot.tflite</code> &middot; probes: <code>tools/model/probe_*.py</code></div></div>
<div class="arrow">&#8595;<small>648 TFLite ops</small></div>
<div class="box done"><h3>3. TFLite &rarr; integer-only C generator <span class="tag done">done, bit-exact</span></h3>
<p><b>parse</b> flatbuffer (<code>tflite_ir.py</code>) &rarr; <b>lower</b> each op: Q31 multipliers, lookup tables, strides, folded bias <code>bias_eff = bias - zp_in * sum(w)</code> &rarr; <b>plan memory</b> (RESHAPE aliases, greedy-by-size arena) &rarr; <b>emit</b> <code>weights.c</code>, <code>model.c</code>, <code>harness.c</code>, <code>model_io.c</code>.</p>
<p class="kv">Reproduces TFLite's fixed-point math exactly: <code>srdhm</code> + rounding shift (FC/CONV half-up, ADD/MUL/BMM half-away), MEAN single/double rounding, integer softmax, table RSQRT/GELU. Whole model: logits identical to the TFLite interpreter on the tested inputs; BMM/softmax intermediates differ by &le;0.01% at rounding ties.</p>
<div class="meta"><code>tools/tflite2c/gen_model.py</code> <code>dump_ref_tensors.py</code> <code>scripts/run/gen_check.sh</code> &middot; docs: <code>docs/GENERATOR.md</code></div></div>
<div class="arrow">&#8595;<small>model.c calls op_*_i8 kernels</small></div>
<div class="grid2" style="max-width:1100px;margin:auto">
<div class="box done"><h3>4a. Kernel libraries <span class="tag done">done</span></h3>
<p><b>B0</b> baseline: <code>ops_ref.c</code>, -O2, plain loops.<br><b>B1</b> software-optimized: <code>ops_opt.c</code>, 2 rows x 4 channels blocking, im2col, packed BMM operands, folded zero points.<br><b>X1</b> = B1 + <code>xqmac8</code> dot products + <code>xrequant</code>.<br><b>X1MAC</b> = <code>xqmac8</code> only, software requant.</p>
<div class="meta">Override mechanism: weak symbols <code>op_fc_i8 / op_bmm_i8 / op_conv2d_i8</code> in the reference library are replaced by the optimized ones.</div></div>
<div class="box done"><h3>4b. Custom instructions <span class="tag done">done in Spike</span></h3>
<p><code>xqmac8 rd, rs1, rs2</code> (custom-0, funct3 0): <code>rd += sum of 8 int8 x int8 lane products</code>, 64-bit accumulator.<br>
<code>xrequant rd, rs1, rs2</code> (funct3 1): <code>(acc * multiplier)</code> via TFLite-exact SRDHM + rounding shift + zero point + saturate to int8; mode 1 half-up, mode 2 half-away.</p>
<div class="meta">Both read three registers (rd is an input) &mdash; a design risk for a 2-read-port register file in RTL. See <code>DESIGN.md</code>.</div></div></div>
<div class="arrow">&#8595;<small>Spike extension + verification</small></div>
<div class="box done"><h3>5. ISA implementation and verification <span class="tag done">done</span></h3>
<p>Spike extension <code>src/spike_ext/xqmac8_spike.cc</code> (installed by <code>scripts/setup/install_xqmac8_spike.sh</code>). C oracle <code>src/kernels/xrequant_ref.h</code>. Host check against TFLite helpers: 20 M random cases. Spike: directed + randomized tests, seeds 1-3, every executed custom instruction compared to the oracle. Result: pass.</p>
<div class="meta"><code>scripts/run/verify_isa.sh</code> &rarr; <code>results/isa_verify.log</code></div></div>
<div class="arrow">&#8595;<small>build for rv64imc_zicsr, run bare-metal</small></div>
<div class="box done"><h3>6. Whole model on Spike <span class="tag done">done</span></h3>
<p>Bare-metal driver (<code>src/gen/target_main.c</code>, HTIF output) runs all 648 ops; per-op counters via <code>csrr minstret</code>. Spike retires 1 instruction/cycle, so results are ISA-level (instruction counts, not real cycles).</p>
<table><tr><th>config</th><th>instructions</th><th>speedup vs B0</th><th>instr/MAC</th><th>logits vs TFLite</th></tr>
<tr><td>B0</td><td>12,598,660,515</td><td>1.00x</td><td>10.05</td><td>bit-exact</td></tr>
<tr><td>B1</td><td>6,478,403,747</td><td>1.94x</td><td>5.17</td><td>bit-exact</td></tr>
<tr><td><b>X1</b></td><td><b>1,522,226,359</b></td><td><b>8.28x</b> (4.26x vs B1)</td><td>1.21</td><td>bit-exact</td></tr>
<tr><td>X1MAC</td><td>1,580,552,607</td><td>7.97x</td><td>1.26</td><td>bit-exact</td></tr></table>
<div class="meta"><code>scripts/run/run_model.sh</code> &rarr; <code>results/model/*.log</code>, <code>profile.md</code></div></div>
<div class="arrow">&#8595;<small>where do the instructions go?</small></div>
<div class="box done"><h3>7. Instruction-mix analysis <span class="tag done">done</span></h3>
<p>Whole model via Spike PC histogram + disassembly (<code>instr_mix.sh</code>); per-stage mix by differencing histograms at op boundaries (<code>op_mix.sh</code>). Findings: in X1, <code>xqmac8</code> is 10.3% of instructions and <code>xrequant</code> only 0.39%; ALU 56%; non-GEMM ops (ADD, MUL, SQDIFF, TRANSPOSE, SOFTMAX, MEAN...) are about half of X1's instructions &mdash; the next bottleneck.</p></div>
<div class="arrow">&#8595;<small>next</small></div>
<div class="box todo"><h3>8. Remaining work <span class="tag todo">not started</span></h3>
<p>Optional: specialize elementwise/LayerNorm kernels, precompute per-channel <code>xrequant</code> control words. Then CV-Wally RTL bring-up and implementing both instructions (third read port), RTL cycles, Synopsys synthesis (area/Fmax), an extension chosen from the measurements, and real W8A8 calibration + accuracy.</p></div>
</section>

<section id="t2" class="tab">
<div class="ctl"><span><b>Config:</b></span><span class="seg" id="cfgseg"><button data-c="B0">B0 baseline</button><button data-c="B1">B1 software-opt</button><button data-c="X1" class="on">X1 xqmac8 + xrequant</button></span>
<span><b>Counts:</b></span><span class="seg" id="mulseg"><button data-m="1" class="on">per block (block 0)</button><button data-m="12">x12 blocks (per inference)</button></span>
<span class="note">Counts are retired instructions measured on Spike. Mix of the stem and block 0 is measured per op; blocks 1-11 are identical in structure (&lt;0.1% difference).</span></div>
<div class="legend"><span><i style="background:#fde4e4;border:1px solid #e6a0a0"></i>xqmac8</span><span><i style="background:#ffe9cf;border:1px solid #f0b878"></i>xrequant</span><span><i style="background:#eef1f7;border:1px solid #d3dae8"></i>standard RV64IMC classes</span><span>Left border: <b style="color:#e0a800">stem</b> / <b style="color:#d62728">GEMM</b> / <b style="color:#8a6bbf">LayerNorm</b> / <b style="color:#7f8c8d">element-wise &amp; data movement</b></span></div>
<div id="flow"></div>
<div class="summary" id="summary"></div>
</section>

<section id="t3" class="tab">
<p class="note" style="max-width:1040px;margin:0 auto 12px">Run everything inside WSL Ubuntu from the repo root. The wrapper script <code>run_model.sh</code> does steps 3-6 in one go; the steps below show what it does underneath.</p>
<div id="steps"></div>
</section>
</main>
<script>
const D = __DATA__;
const CLS = ["load","store","alu","multiply","branch","jump","xqmac8","xrequant","csr","divide"];
let cfg = "X1", mul = 1;
const fmt = n => n.toLocaleString("en-US");
const kindOf = n => n.includes("projection")||n.includes("MLP")||n.includes("Scores")||n.includes("Context")||n.includes("Patch")?"gemm":(n.startsWith("LayerNorm")?"norm":"ew");
function chips(mix,total){
  const m={load:mix.load,store:mix.store,alu:mix.alu,multiply:mix.multiply,"branch+jump":mix.branch+mix.jump,xqmac8:mix.xqmac8,xrequant:mix.xrequant,other:mix.csr+mix.divide};
  return Object.entries(m).filter(([k,v])=>v>0).map(([k,v])=>`<span class="chip ${k=="xqmac8"?"x1":k=="xrequant"?"xr":""}">${k} <b>${fmt(v*mul)}</b> <i>${(100*v/total).toFixed(1)}%</i></span>`).join("");
}
function stageHtml(s,blockTotal){
  const c=s.cfg[cfg], k=s.group=="stem"?"stem":kindOf(s.name);
  const sp = D.stages.length ? "" : "";
  return `<div class="stage ${k}"><div><h4>${s.name}</h4><div class="ops">TFLite ops ${s.ops}: ${s.tfl}<br>tensor: ${s.shape}</div><div class="fn">${s.cfn}</div></div>
  <div><p class="what">${s.what}</p><div class="tot"><b>${fmt(c.total*mul)}</b> instructions${blockTotal?` &middot; ${(100*c.total/blockTotal).toFixed(1)}% of block`:""} <span class="note">(B0 ${(s.cfg.B0.total/1e6).toFixed(2)} M &rarr; B1 ${(s.cfg.B1.total/1e6).toFixed(2)} M &rarr; X1 ${(s.cfg.X1.total/1e6).toFixed(2)} M per block)</span></div>
  <div class="chips">${chips(c.mix,c.total)}</div></div></div>`;
}
function render(){
  const stem=D.stages.filter(s=>s.group=="stem"), blk=D.stages.filter(s=>s.group=="block");
  const bt=blk.reduce((a,s)=>a+s.cfg[cfg].total,0), st=stem.reduce((a,s)=>a+s.cfg[cfg].total,0), t=D.tail[cfg];
  const arrow=(l)=>`<div class="arrow">&#8595;<small>${l}</small></div>`;
  let h=`<div class="io"><b>INPUT</b> &mdash; 224x224x3 image, int8 (embedded in <code>model_io.c</code>, copied into the arena by <code>target_main.c</code>)</div>`+arrow("");
  h+=stem.map(s=>stageHtml(s,0)).join(arrow("tokens 197 x 192"));
  h+=arrow("residual stream, 197 x 192 int8");
  h+=`<div class="blockwrap"><div class="cap">Transformer block &times; 12 (this page shows block 0) &mdash; ${fmt(bt*mul)} instructions per block${mul==12?" x12":""} (${cfg})</div>`;
  const group=(a,b,label)=>blk.slice(a,b).map(s=>stageHtml(s,bt)).join(arrow(label));
  h+=`<div class="note" style="margin:4px 0"><b>Attention half</b> (pre-norm)</div>`+group(0,12,"")+`<div class="note" style="margin:8px 0 4px"><b>MLP half</b> (pre-norm)</div>`+group(12,blk.length,"");
  h+=`</div>`+arrow("block output feeds the next block; after block 11:");
  const tailBox=(t_,n,w,fn,sh)=>`<div class="stage norm"><div><h4>${n}</h4><div class="ops">${sh}</div><div class="fn">${fn}</div></div><div><p class="what">${w}</p><div class="tot"><b>${fmt(t_)}</b> instructions (mix not measured per class for this stage)</div></div></div>`;
  h+=tailBox(t.final_norm,"Final LayerNorm","Same LayerNorm op sequence as inside the blocks, applied to all 197 tokens.","op_mean_i8, op_sqdiff_i8, op_lut_i8, op_mul_i8, op_add_i8","TFLite ops 632-645")+arrow("")
   +tailBox(t.cls,"Take the CLS token","Slice token 0 out of the 197 tokens.","op_slice_i8","TFLite op 646 &middot; 197x192 -> 1x192")+arrow("")
   +tailBox(t.head,"Classification head (192 -> 1000)","Fully connected to 1000 ImageNet classes; logits are compared with TFLite (bit-exact) and argmax gives top-1.","op_fc_i8 -> gemm_nt_rows","TFLite op 647 &middot; 1x192 x 192x1000")+arrow("");
  h+=`<div class="io"><b>OUTPUT</b> &mdash; 1000 int8 logits &rarr; top-1 class (sample image: class 960, matches the TFLite golden)</div>`;
  document.getElementById("flow").innerHTML=h;
  const W=D.whole, rows=["B0","B1","X1"].map(c=>{const m=W[c];return `<tr><td>${c}</td><td>${fmt(m.total)}</td>`+["load","store","alu","multiply","branch","jump","xqmac8","xrequant"].map(k=>`<td>${fmt(m[k])}<br><span class="note">${(100*m[k]/m.total).toFixed(2)}%</span></td>`).join("")+"</tr>"}).join("");
  document.getElementById("summary").innerHTML=`<b>Exact whole-inference mix (all 648 ops, Spike PC histogram)</b><table><tr><th>config</th><th>total</th><th>load</th><th>store</th><th>alu</th><th>multiply</th><th>branch</th><th>jump</th><th>xqmac8</th><th>xrequant</th></tr>${rows}</table>
  <p class="note">Selected config ${cfg}: stem ${fmt(st)} + 12 x block 0 (${fmt(bt)}) + final norm/CLS/head ${fmt(t.final_norm+t.cls+t.head)}. In X1, xrequant executes once per FC/BMM output element (6.0 M times), against 157.7 M xqmac8 and 854.8 M ALU instructions.</p>`;
}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("nav button").forEach(x=>x.classList.remove("on"));b.classList.add("on");document.querySelectorAll(".tab").forEach(t=>t.classList.remove("on"));document.getElementById(b.dataset.t).classList.add("on")});
document.querySelectorAll("#cfgseg button").forEach(b=>b.onclick=()=>{document.querySelectorAll("#cfgseg button").forEach(x=>x.classList.remove("on"));b.classList.add("on");cfg=b.dataset.c;render()});
document.querySelectorAll("#mulseg button").forEach(b=>b.onclick=()=>{document.querySelectorAll("#mulseg button").forEach(x=>x.classList.remove("on"));b.classList.add("on");mul=+b.dataset.m;render()});

const STEPS=[
["0. Open a shell and activate the environment","Everything runs in WSL Ubuntu. Toolchain: <code>riscv64-unknown-elf-gcc</code>; Spike is installed in <code>~/riscv</code>; Python venv in <code>~/aca-venv</code>.",
`cd /mnt/c/Users/ryang/OneDrive/Documents/Advanced_Computer_Architecture_course_project
source ~/aca-venv/bin/activate
export LD_LIBRARY_PATH=$HOME/riscv:$HOME/riscv/lib:$LD_LIBRARY_PATH`,"One-time setup: <code>bash scripts/setup/setup_host_venv.sh</code> (numpy, ai-edge-litert, matplotlib) and <code>bash scripts/setup/install_xqmac8_spike.sh</code> (copies the xqmac8/xrequant extension into the Spike source tree and rebuilds it)."],
["1. Dump TFLite reference tensors (golden data)","Runs the real TFLite interpreter on the sample image and writes every tensor to <code>build/ref/t&lt;N&gt;.bin</code>. These become the embedded input and the golden outputs the generated C is checked against.",
`python tools/tflite2c/dump_ref_tensors.py build/ref`,"Variants for extra test inputs: add <code>flip</code> or <code>invert</code> as a second argument (and use <code>REF_VARIANT=flip</code> with the scripts)."],
["2. Generate the C workload from the .tflite","Parses the model, lowers all 648 ops, plans the arena, and writes C. <code>--ref</code> also emits <code>model_io.c</code> with the input and golden bytes embedded. <code>--ops START:END</code> selects an op range (end exclusive).",
`python tools/tflite2c/gen_model.py --ops 0:648 --out build/gen_target --ref build/ref`,"Outputs in <code>build/gen_target/</code>: <code>weights.c</code> (~6.3 MB of int8 weights, tables, params), <code>model.c</code> (one call per op, with profile marks), <code>model.h</code>, <code>harness.c</code>, <code>model_io.c</code>."],
["3. (Optional) Check the generated C on the host","Compiles the generated model with the host gcc and compares every tensor to TFLite before touching the RISC-V toolchain. Runs once with every tensor kept and once with buffer reuse.",
`bash scripts/run/gen_check.sh 0:648
# check the B1 kernels too:
HOST_EXTRA=src/gen/ops_opt.c bash scripts/run/gen_check.sh 0:648`,"Expected: mismatches=0 on the logits; BMM/SOFTMAX intermediate tensors may show up to 0.01% tie differences (flagged as approx)."],
["4. Build for RV64IMC","One shared set of objects (weights, model, I/O, driver, startup), plus one kernel library per configuration, linked with <code>src/startup/gen.ld</code> (64 KiB stack).",
`bash scripts/build/build_model.sh build/gen_target build/model_target B0 B1 X1 X1MAC`,`What it runs underneath (flags are the same for all objects):
riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \\
    -ffreestanding -nostdlib -nostartfiles -O2 -DMODEL_PROF -c model.c ...
# B0   : + src/gen/ops_ref.c
# B1   : + src/gen/ops_opt.c
# X1   : + src/gen/ops_opt.c  -DGEMM_XQMAC8 -DUSE_XREQUANT
# X1MAC: + src/gen/ops_opt.c  -DGEMM_XQMAC8
Output: build/model_target/<cfg>/model.elf and model.dis (disassembly)`],
["5. Run on Spike","B0 and B1 use the plain RV64IMC; X1 configs need the custom extension. <code>--isa=RV64IMC</code> keeps the C extension on and floating point off.",
`SPIKE=$HOME/riscv/bin/spike
$SPIKE --isa=RV64IMC build/model_target/B0/model.elf
$SPIKE --isa=RV64IMC build/model_target/B1/model.elf
$SPIKE --isa=RV64IMC --extension=xqmac8 build/model_target/X1/model.elf
$SPIKE --isa=RV64IMC --extension=xqmac8 build/model_target/X1MAC/model.elf`,
`Expected output (X1):
PROF op=0 kind=TRANSPOSE macs=0 instret=4167811 cycles=4167811
PROF op=1 kind=CONV_2D macs=28901376 instret=14401363 cycles=14401363
...                                     (one line per op, 648 lines)
TOTAL instret=1522226359 cycles=1522226359
CHECK t776 n=1000 mismatches=0 max_diff=0 top1=960 golden_top1=960
RESULT PASS`],
["6. Steps 1-5 in one command, plus the profile table","Generates, builds and runs the selected configurations, saves the raw logs and summarizes per-op and per-section instruction counts.",
`bash scripts/run/run_model.sh                 # all ops, B0 B1 X1 X1MAC
bash scripts/run/run_model.sh 56:60 X1         # only ops 56-59 (block-0 MLP), X1`,"Writes <code>results/model/&lt;cfg&gt;.log</code> and <code>results/model/profile.md</code> (instructions by op kind and by model section, speedups, correctness)."],
["7. Whole-model instruction mix","Runs Spike with <code>-g</code> (PC histogram), joins it with the disassembly, and classifies every executed instruction (load, store, ALU, multiply, branch, jump, xqmac8, xrequant...).",
`bash scripts/run/instr_mix.sh                 # -> results/model/instr_mix.md
# underneath:  spike -g --isa=RV64IMC [--extension=xqmac8] model.elf 2> hist.txt
#              python tools/analysis/instr_mix.py X1=model.elf:hist.txt`,"Also reports code size, instructions per MAC, and the top C functions with their own mix."],
["8. Per-stage mix (what the Network tab shows)","Stops Spike at every op boundary with <code>--instructions=N</code> and subtracts consecutive PC histograms, giving the exact instruction classes of each op for stem + block 0.",
`bash scripts/run/op_mix.sh                    # ~6 min; -> results/model/op_mix.{json,md}
python tools/analysis/make_flow_html.py       # regenerates this page`,"Needs step 6 first (it uses the per-op counts in <code>results/model/*.log</code>)."],
["9. Verify the custom instructions","20 M random host cases for the xrequant oracle, then a bare-metal Spike program that executes xqmac8/xrequant with directed and random operands and compares each result to the C oracle.",
`bash scripts/run/verify_isa.sh                # seeds 1 2 3 -> results/isa_verify.log`,"Pass condition: the Spike program exits with tohost = 1 for every seed."]
];
document.getElementById("steps").innerHTML=STEPS.map(([t,d,c,x])=>`<div class="step"><h3>${t}</h3><div class="body"><p>${d}</p><pre>${c.replace(/&/g,"&amp;").replace(/</g,"&lt;")}<button class="cp">copy</button></pre><p class="note">${x||""}</p></div></div>`).join("");
document.querySelectorAll(".cp").forEach(b=>b.onclick=()=>{navigator.clipboard.writeText(b.parentElement.innerText.replace(/copy$/,"").trim());b.textContent="copied";setTimeout(()=>b.textContent="copy",1200)});
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
