// Unit testbench for src/mdu/xrequant.sv. Vectors come from the C oracle (tests/gen_xrequant_vectors.c).
// The unit is pipelined (Execute registers, Memory result), so each case is applied for one clock and the
// result is read after the clock edge. Back-to-back cases are applied every cycle to check pipelining too.
// Run: vcs -sverilog -full64 flopenrc.sv xrequant.sv xrequant_tb.sv -o simv_rq && ./simv_rq +VEC=xrequant_vectors.hex
module xrequant_tb;
  localparam MAXV = 120000;
  logic [63:0] mem [0:3*MAXV-1];
  logic [63:0] a, b, y;
  logic clk = 0, reset = 1;
  string vec;
  integer n, i, errors;

  xrequant #(64) dut(.clk, .reset, .StallM(1'b0), .FlushM(1'b0), .ForwardedSrcAE(a), .ForwardedSrcBE(b), .ResultM(y));

  always #5 clk = ~clk;

  initial begin
    if (!$value$plusargs("VEC=%s", vec)) vec = "xrequant_vectors.hex";
    for (i = 0; i < 3*MAXV; i++) mem[i] = 64'hx;
    $readmemh(vec, mem);
    n = 0; errors = 0;
    a = 0; b = 0;
    repeat (2) @(posedge clk);
    reset = 0;
    // count cases
    for (i = 0; i < MAXV; i++) begin
      if (^mem[3*i] === 1'bx) break;
      n++;
    end
    // apply case i at cycle i; its result appears after the following edge, when case i+1 is applied
    for (i = 0; i <= n; i++) begin
      #1;
      if (i > 0 && y !== mem[3*(i-1)+2]) begin
        errors++;
        if (errors <= 10) $display("MISMATCH case %0d a=%h b=%h got=%h exp=%h", i-1, mem[3*(i-1)], mem[3*(i-1)+1], y, mem[3*(i-1)+2]);
      end
      if (i < n) begin a = mem[3*i]; b = mem[3*i+1]; end
      @(posedge clk);
    end
    $display("xrequant_tb: %0d cases, %0d mismatches -> %s", n, errors, errors == 0 && n > 0 ? "PASS" : "FAIL");
    $finish;
  end
endmodule
