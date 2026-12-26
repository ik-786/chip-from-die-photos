// Counts up or down, can be set
module counter(input clk, input rst, input up, input down, input load, input [3:0] d, output reg [7:0] q, output zero);
  always @(posedge clk)
    if (rst) q <= 0;
    else if (load) q <= {q[3:0], d};
    else if (up & ~down) q <= q + 1;
    else if (down & ~up) q <= q - 1;
  assign zero = q == 0;
endmodule
