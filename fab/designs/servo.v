// Moves two servos: pulses whose widths go slowly to where they shall be
module servo(input clk, input rst, input set, input which, input [4:0] to, output reg p, output reg q, output moving);
  reg [4:0] t, a, b, ga, gb;
  assign moving = a != ga || b != gb;
  always @(posedge clk)
    if (rst) begin t <= 0; a <= 15; b <= 15; ga <= 15; gb <= 15; p <= 0; q <= 0; end
    else begin
      t <= t + 1; p <= t < a; q <= t < b;
      if (set) begin if (which) gb <= to; else ga <= to; end
      if (t == 31) begin if (a < ga) a <= a + 1; else if (a > ga) a <= a - 1; if (b < gb) b <= b + 1; else if (b > gb) b <= b - 1; end
    end
endmodule
