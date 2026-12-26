// Square root of a number of ten bits, one digit per clock
module root(input clk, input rst, input start, input [9:0] n, output [4:0] r, output [5:0] rest, output ready);
  reg [9:0] x; reg [6:0] a; reg [4:0] q; reg [2:0] k;
  wire [8:0] m = {a, x[9:8]}; wire [8:0] t = {2'b0, q, 2'b01};
  assign ready = k == 0; assign r = q; assign rest = a[5:0];
  always @(posedge clk)
    if (rst) begin x <= 0; a <= 0; q <= 0; k <= 0; end
    else if (start) begin x <= n; a <= 0; q <= 0; k <= 5; end
    else if (!ready) begin
      k <= k - 1; x <= x << 2;
      if (m >= t) begin a <= m - t; q <= {q[3:0], 1'b1}; end else begin a <= m[6:0]; q <= {q[3:0], 1'b0}; end
    end
endmodule
