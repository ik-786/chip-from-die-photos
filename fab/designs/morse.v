// A beacon that says HELLO WORLD in Morse code
module morse(input clk, input rst, input key, input slow, output lamp, output word, output [3:0] letter);
  reg [3:0] at; reg [4:0] rest; reg [2:0] t; reg on, half;
  reg [4:0] code;  // from the right: 0 dot, 1 dash, and a one after the last
  always @* case (at)
    0: code = 5'b10000; 1: code = 5'b00010; 2: code = 5'b10010; 3: code = 5'b10010; 4: code = 5'b01111; 5: code = 5'b00001;
    6: code = 5'b01110; 7: code = 5'b01111; 8: code = 5'b01010; 9: code = 5'b10010; default: code = 5'b01001;
  endcase
  assign lamp = on & (at != 5); assign word = at == 5; assign letter = at;
  wire step = ~slow | half;
  always @(posedge clk)
    if (rst) begin at <= 0; rest <= 5'b10000; t <= 0; on <= 1; half <= 0; end
    else begin
      half <= ~half;
      if (step & ~key) begin
        if (t != 0) t <= t - 1;
        else if (on) begin on <= 0; rest <= rest >> 1; t <= (rest >> 1) == 1 ? 2 : 0; end
        else if (rest == 1 || at == 5) begin at <= at == 10 ? 0 : at + 1; on <= 1; rest <= 0; t <= 0; end
        else if (rest == 0) begin rest <= code; t <= code[0] && code != 1 ? 2 : 0; on <= 1; end
        else begin on <= 1; t <= rest[0] ? 2 : 0; end
      end
    end
endmodule
