// A sine wave of any frequency from a table of a quarter of a period
module sine(input clk, input rst, input set, input [5:0] f, output [5:0] wave, output sync);
  reg [7:0] phase; reg [5:0] step; reg [4:0] v;
  wire [3:0] i = phase[6] ? ~phase[5:2] : phase[5:2];
  always @* case (i)
    0: v = 2; 1: v = 5; 2: v = 7; 3: v = 10; 4: v = 13; 5: v = 16; 6: v = 18; 7: v = 21;
    8: v = 23; 9: v = 25; 10: v = 26; 11: v = 28; 12: v = 29; 13: v = 30; 14: v = 31; 15: v = 31;
  endcase
  assign wave = phase[7] ? 6'd31 - v : 6'd32 + v; assign sync = phase < step;
  always @(posedge clk)
    if (rst) begin phase <= 0; step <= 1; end
    else begin if (set) step <= f; phase <= phase + step; end
endmodule
