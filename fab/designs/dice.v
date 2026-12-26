// Two dice: they roll while the button is down
module dice(input clk, input rst, input roll, output [6:0] a, output [6:0] b, output pair);
  reg [2:0] x, y; reg [6:0] noise;
  function [6:0] dots(input [2:0] n);  // seven lamps: tl, tr, ml, m, mr, bl, br
    case (n) 1: dots = 7'b0001000; 2: dots = 7'b1000001; 3: dots = 7'b1001001; 4: dots = 7'b1100011; 5: dots = 7'b1101011; 6: dots = 7'b1110111; default: dots = 0; endcase
  endfunction
  always @(posedge clk)
    if (rst) begin x <= 1; y <= 3; noise <= 7'h2b; end
    else begin
      noise <= {noise[5:0], noise[6] ^ noise[5]};
      if (roll) begin x <= x == 6 ? 1 : x + 1; if (x == 6 || noise[2]) y <= y == 6 ? 1 : y + 1; end
    end
  assign a = dots(x); assign b = dots(y); assign pair = x == y;
endmodule
