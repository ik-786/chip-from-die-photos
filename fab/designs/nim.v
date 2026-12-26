// Plays Nim with three heaps of up to seven matches, and wins if it can
module nim(input clk, input rst, input deal, input [2:0] a, input [2:0] b, input [2:0] c, input move, input [1:0] heap, input [2:0] take,
           output [2:0] left, output [1:0] my_heap, output [2:0] my_take, output won, output bad);
  reg [2:0] x, y, z; reg turn, w, err;
  wire [2:0] s = x ^ y ^ z, fx = x ^ s, fy = y ^ s, fz = z ^ s;
  wire mx = s != 0 && fx < x, my = s != 0 && fy < y, mz = s != 0 && fz < z;
  assign my_heap = mx ? 1 : my ? 2 : mz ? 3 : x != 0 ? 1 : y != 0 ? 2 : z != 0 ? 3 : 0;
  assign my_take = !turn ? 0 : mx ? x - fx : my ? y - fy : mz ? z - fz : my_heap != 0;
  assign left = heap == 1 ? x : heap == 2 ? y : heap == 3 ? z : {turn, w, err}; assign won = w; assign bad = err;
  wire [2:0] h = heap == 1 ? x : heap == 2 ? y : z;
  always @(posedge clk)
    if (rst) begin x <= 0; y <= 0; z <= 0; turn <= 0; w <= 0; err <= 0; end
    else if (deal) begin x <= a; y <= b; z <= c; turn <= 0; w <= 0; err <= 0; end
    else if (turn) begin
      turn <= 0;
      if (my_heap == 1) x <= x - my_take; if (my_heap == 2) y <= y - my_take; if (my_heap == 3) z <= z - my_take;
      if (x + y + z == my_take) w <= 1;
    end else if (move) begin
      if (heap == 0 || take == 0 || take > h) err <= 1;
      else begin err <= 0; turn <= 1; if (heap == 1) x <= x - take; if (heap == 2) y <= y - take; if (heap == 3) z <= z - take; end
    end
endmodule
