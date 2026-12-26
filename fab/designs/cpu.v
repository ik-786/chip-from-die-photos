// A processor of four bits with its program: 16 instructions
module cpu(input clk, input rst, input run, input [3:0] in, output reg [3:0] out, output strobe, output [3:0] pc_out);
  reg [3:0] pc, a, b; reg c; reg [6:0] op;
  // op[6:4]: 0 a = n, 1 a = a + n, 2 a = a + b, 3 b = a, 4 a = in, 5 out = a, 6 jump to n if carry, 7 jump to n
  always @* case (pc)
     0: op = {3'd4, 4'd0};   // a = in
     1: op = {3'd3, 4'd0};   // b = a
     2: op = {3'd2, 4'd0};   // a = 2 a
     3: op = {3'd2, 4'd0};   // a = 3 a
     4: op = {3'd1, 4'd5};   // a = a + 5
     5: op = {3'd5, 4'd0};   // out
     6: op = {3'd6, 4'd11};
     7: op = {3'd1, 4'd3};
     8: op = {3'd6, 4'd0};
     9: op = {3'd5, 4'd0};
    10: op = {3'd7, 4'd7};
    11: op = {3'd1, 4'd9};
    12: op = {3'd3, 4'd0};
    13: op = {3'd5, 4'd0};
    14: op = {3'd6, 4'd4};
    15: op = {3'd7, 4'd0};
  endcase
  wire [4:0] add = a + (op[4] ? op[3:0] : b);
  assign strobe = run && op[6:4] == 5; assign pc_out = pc;
  always @(posedge clk)
    if (rst) begin pc <= 0; a <= 0; b <= 0; c <= 0; out <= 0; end
    else if (run) begin
      pc <= pc + 1;
      case (op[6:4])
        0: a <= op[3:0];
        1, 2: {c, a} <= add;
        3: b <= a;
        4: a <= in;
        5: out <= a;
        6: if (c) pc <= op[3:0];
        7: pc <= op[3:0];
      endcase
    end
endmodule
