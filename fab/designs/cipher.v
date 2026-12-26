// A stream cipher of three shift registers that turn each other: the key goes in bit by bit
module cipher(input clk, input rst, input feed, input key, input run, input [1:0] plain, output [1:0] out, output busy);
  reg [8:0] a; reg [10:0] b; reg [12:0] c; reg [4:0] warm;
  wire ta = a[8] ^ a[4] ^ (a[7] & a[6]), tb = b[10] ^ b[5] ^ (b[9] & b[8]), tc = c[12] ^ c[6] ^ (c[11] & c[10]);
  assign busy = warm != 0;
  assign out = busy ? 2'b0 : plain ^ {ta ^ tb ^ tc, a[2] ^ b[3] ^ c[5]};
  always @(posedge clk)
    if (rst) begin a <= 9'h155; b <= 11'h2aa; c <= 13'h1c71; warm <= 20; end
    else if (feed | run | busy) begin
      a <= {a[7:0], tc ^ a[1] ^ (feed & key)}; b <= {b[9:0], ta ^ b[2]}; c <= {c[11:0], tb ^ c[4]};
      if (feed) warm <= 20; else if (busy) warm <= warm - 1;
    end
endmodule
