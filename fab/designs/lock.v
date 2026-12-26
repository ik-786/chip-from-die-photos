// A lock with four keys: opens after 2 0 3 1 1, and gives an alarm after three wrong attempts
module lock(input clk, input rst, input [3:0] key, input shut, output reg open, output reg alarm, output [2:0] lamp);
  reg [3:0] last; reg [2:0] at; reg wrong; reg [1:0] tries;
  wire [3:0] hit = key & ~last;
  reg [3:0] want;
  always @* case (at) 0: want = 4; 1: want = 1; 2: want = 8; 3: want = 2; default: want = 2; endcase
  assign lamp = at;
  always @(posedge clk) begin
    last <= key;
    if (rst) begin at <= 0; wrong <= 0; tries <= 0; open <= 0; alarm <= 0; last <= 0; end
    else if (open) begin if (shut) open <= 0; end
    else if (hit != 0 && !alarm) begin
      if (at == 4) begin
        at <= 0; wrong <= 0;
        if (!wrong && hit == want) begin open <= 1; tries <= 0; end
        else begin tries <= tries + 1; if (tries == 2) alarm <= 1; end
      end else begin at <= at + 1; if (hit != want) wrong <= 1; end
    end
  end
endmodule
