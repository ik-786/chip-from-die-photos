// Sends bytes: start bit, eight bits, even parity, stop bit; four clocks per bit
module uart(input clk, input rst, input send, input [7:0] data, output tx, output busy);
  reg [9:0] bits; reg [3:0] left; reg [1:0] pace; reg line;
  assign busy = left != 0; assign tx = line;
  always @(posedge clk)
    if (rst) begin left <= 0; line <= 1; pace <= 0; bits <= 0; end
    else if (!busy) begin line <= 1; pace <= 0; if (send) begin bits <= {1'b1, ^data, data}; left <= 11; line <= 0; end end
    else begin
      pace <= pace + 1;
      if (pace == 3) begin left <= left - 1; line <= bits[0]; bits <= {1'b1, bits[9:1]}; end
    end
endmodule
