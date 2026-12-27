// SAED32 whole-tag writes only. The high nibble is synchronous logic,
// not another padded macro. CVW's CacheTagMem ties BWEB low.
module ram1p1rwbe_64x44 (
  input  logic        CLK, CEB, WEB,
  input  logic [5:0]  A,
  input  logic [43:0] D, BWEB,
  output logic [43:0] Q
);
  wire web = WEB | (|BWEB);
  wire [31:0] q32;
  wire [7:0] q8;
  logic [3:0] mem4 [63:0];
  logic [3:0] q4;

  SRAM1RW64x32 s32 (
    .A(A), .CE(CLK), .WEB(web), .OEB(1'b0), .CSB(CEB),
    .I(D[31:0]), .O(q32)
  );
  SRAM1RW64x8 s8 (
    .A(A), .CE(CLK), .WEB(web), .OEB(1'b0), .CSB(CEB),
    .I(D[39:32]), .O(q8)
  );
  always_ff @(posedge CLK) begin
    if (!CEB) begin
      if (!web) mem4[A] <= D[43:40];
      else      q4 <= mem4[A];
    end
  end
  assign Q = {q4, q8, q32};
endmodule
