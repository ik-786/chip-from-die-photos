// Keeps the four largest of the numbers that it has seen, in order
module sorter(input clk, input rst, input push, input [3:0] d, input [1:0] pick, output [3:0] q, output [2:0] count, output full);
  reg [3:0] a, b, c, e; reg [2:0] n;
  wire ga = d > a, gb = d > b, gc = d > c, ge = d > e;
  always @(posedge clk)
    if (rst) begin a <= 0; b <= 0; c <= 0; e <= 0; n <= 0; end
    else if (push) begin
      if (!full) n <= n + 1;
      if (ga) begin a <= d; b <= a; c <= b; e <= c; end
      else if (gb) begin b <= d; c <= b; e <= c; end
      else if (gc) begin c <= d; e <= c; end
      else if (ge) e <= d;
    end
  assign q = pick == 0 ? a : pick == 1 ? b : pick == 2 ? c : e;
  assign count = n; assign full = n == 4;
endmodule
