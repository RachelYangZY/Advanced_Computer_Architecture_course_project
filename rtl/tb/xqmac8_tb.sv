// Unit testbench for src/ieu/xqmac8.sv. Vectors come from the C oracle (tests/gen_xqmac8_vectors.c).
// Run: vcs -sverilog -full64 xqmac8.sv xqmac8_tb.sv -o simv && ./simv +VEC=xqmac8_vectors.hex
module xqmac8_tb;
  localparam MAXV = 120000;
  logic [63:0] mem [0:3*MAXV-1];
  logic [63:0] a, b, y;
  string vec;
  integer n, i, errors;

  xqmac8 #(64) dut(a, b, y);

  initial begin
    if (!$value$plusargs("VEC=%s", vec)) vec = "xqmac8_vectors.hex";
    for (i = 0; i < 3*MAXV; i++) mem[i] = 64'hx;
    $readmemh(vec, mem);
    n = 0; errors = 0;
    for (i = 0; i < MAXV; i++) begin
      if (^mem[3*i] === 1'bx) break;
      a = mem[3*i]; b = mem[3*i+1];
      #1;
      if (y !== mem[3*i+2]) begin
        errors++;
        if (errors <= 10) $display("MISMATCH case %0d a=%h b=%h got=%h exp=%h", i, a, b, y, mem[3*i+2]);
      end
      n++;
    end
    $display("xqmac8_tb: %0d cases, %0d mismatches -> %s", n, errors, errors == 0 && n > 0 ? "PASS" : "FAIL");
    $finish;
  end
endmodule
