// CRC-16 (CCITT) of a stream of bits, four outputs at a time
module crc(input clk, input rst, input valid, input bit_in, input clear, input [1:0] show, output [3:0] nibble, output ok);
  reg [15:0] c;
  wire f = c[15] ^ bit_in;
  always @(posedge clk)
    if (rst | clear) c <= 16'hffff;
    else if (valid) c <= {c[14:12], c[11] ^ f, c[10:5], c[4] ^ f, c[3:0], f};
  assign nibble = show == 0 ? c[3:0] : show == 1 ? c[7:4] : show == 2 ? c[11:8] : c[15:12];
  assign ok = c == 16'h1d0f;
endmodule
