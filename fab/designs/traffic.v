// Traffic lights of a crossing, with a button for pedestrians and a detector in the side road
module traffic(input clk, input rst, input car, input walk, input night, output [2:0] main, output [2:0] side, output go, output wait_lamp);
  reg [2:0] s; reg [3:0] t; reg asked;
  always @(posedge clk)
    if (rst) begin s <= 0; t <= 0; asked <= 0; end
    else begin
      if (walk) asked <= 1;
      t <= t + 1;
      case (s)
        0: if (t >= 7 && (car | asked)) begin s <= 1; t <= 0; end else if (t == 15) t <= 7;
        1: if (t == 2) begin s <= 2; t <= 0; end
        2: if (t == 1) begin s <= 3; t <= 0; end
        3: begin if (t == 0) asked <= 0; if (t == 9 || (!car && t >= 5)) begin s <= 4; t <= 0; end end
        4: if (t == 2) begin s <= 5; t <= 0; end
        5: if (t == 1) begin s <= night ? 6 : 0; t <= 0; end
        default: if (!night) begin s <= 0; t <= 0; end
      endcase
    end
  // red, yellow, green
  assign main = s == 0 ? 3'b001 : s == 1 ? 3'b010 : s == 5 ? 3'b110 : s == 6 ? {1'b0, t[1], 1'b0} : 3'b100;
  assign side = s == 3 ? 3'b001 : s == 4 ? 3'b010 : s == 2 ? 3'b110 : s == 6 ? {1'b0, t[1], 1'b0} : 3'b100;
  assign go = s == 3 && t < 5; assign wait_lamp = asked;
endmodule
