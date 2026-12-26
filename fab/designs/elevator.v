// An elevator for four floors
module elevator(input clk, input rst, input [3:0] call, input hold, output [1:0] floor, output up, output down, output door, output [3:0] lamps);
  reg [1:0] at; reg [3:0] want; reg [2:0] t; reg dir, moving, open_;
  wire above = |(want & (4'b1110 << at)), below = |(want & ~(4'b1111 << at)), here = want[at];
  assign floor = at; assign up = moving & dir; assign down = moving & ~dir; assign door = open_; assign lamps = want;
  always @(posedge clk)
    if (rst) begin at <= 0; want <= 0; t <= 0; dir <= 1; moving <= 0; open_ <= 0; end
    else begin
      want <= want | call;
      if (open_) begin
        if (hold) t <= 0; else t <= t + 1;
        if (t == 5 && !hold) open_ <= 0;
        want <= (want | call) & ~(4'b1 << at);
      end else if (moving) begin
        t <= t + 1;
        if (t == 3) begin at <= dir ? at + 1 : at - 1; moving <= 0; t <= 0; end
      end else begin
        t <= 0;
        if (here) open_ <= 1;
        else if (dir ? above : below) moving <= 1;
        else if (dir ? below : above) begin dir <= ~dir; moving <= 1; end
      end
    end
endmodule
