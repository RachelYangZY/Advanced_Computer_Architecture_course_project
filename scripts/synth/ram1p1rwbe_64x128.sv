// SAED32 cache data. CVW's ram1p1rwe (I$) drives BWEB='0, while
// ram1p1rwbe (D$) replicates each active-low byte mask bit eight times.
module ram1p1rwbe_64x128 (
  input  logic         CLK, CEB, WEB,
  input  logic [5:0]   A,
  input  logic [127:0] D, BWEB,
  output logic [127:0] Q
);
  for (genvar b = 0; b < 16; b++) begin : bytes
    wire web_b = WEB | (|BWEB[8*b +: 8]);
    SRAM1RW64x8 s (
      .A(A), .CE(CLK), .WEB(web_b), .OEB(1'b0), .CSB(CEB),
      .I(D[8*b +: 8]), .O(Q[8*b +: 8])
    );
  end
endmodule
