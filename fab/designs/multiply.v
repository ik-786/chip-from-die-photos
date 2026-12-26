// Multiplies two numbers of six bits, one bit per clock, and adds up the products
module multiply(input clk, input rst, input start, input clear, input [5:0] a, input [5:0] b, output [7:0] sum, output busy);
  reg [11:0] acc, x; reg [5:0] m;
  assign sum = acc[11:4] ^ {4'b0, acc[3:0]}; assign busy = m != 0;
  always @(posedge clk)
    if (rst) begin acc <= 0; x <= 0; m <= 0; end
    else if (!busy) begin if (clear) acc <= 0; if (start) begin x <= {6'b0, a}; m <= b; end end
    else begin if (m[0]) acc <= acc + x; x <= x << 1; m <= m >> 1; end
endmodule
