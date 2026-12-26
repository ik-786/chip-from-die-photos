// Greatest common divisor by subtraction
module gcd(input clk, input rst, input start, input [6:0] a, input [6:0] b, output [6:0] y, output ready);
  reg [6:0] u, v; reg run;
  assign y = u; assign ready = ~run;
  always @(posedge clk)
    if (rst) begin u <= 0; v <= 0; run <= 0; end
    else if (start) begin u <= a; v <= b; run <= 1; end
    else if (run) begin
      if (v == 0) run <= 0;
      else if (u >= v) u <= u - v;
      else begin u <= v; v <= u; end
    end
endmodule
