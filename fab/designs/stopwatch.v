// Three decimal digits, shown one after the other on seven segments
module stopwatch(input clk, input rst, input go, input lap, output [6:0] seg, output reg [2:0] digit);
  reg [3:0] a, b, c, sa, sb, sc; reg lap1, frozen;
  reg [3:0] n;
  always @* case (1'b1) digit[0]: n = frozen ? sa : a; digit[1]: n = frozen ? sb : b; default: n = frozen ? sc : c; endcase
  reg [6:0] s;
  always @* case (n) 0: s = 7'h3f; 1: s = 7'h06; 2: s = 7'h5b; 3: s = 7'h4f; 4: s = 7'h66; 5: s = 7'h6d; 6: s = 7'h7d; 7: s = 7'h07; 8: s = 7'h7f; 9: s = 7'h6f; default: s = 0; endcase
  assign seg = s;
  always @(posedge clk) begin
    lap1 <= lap; digit <= rst ? 1 : {digit[1:0], digit[2]};
    if (rst) begin {a, b, c, sa, sb, sc, frozen, lap1} <= 0; end
    else begin
      if (lap & ~lap1) begin frozen <= ~frozen; if (!frozen) begin sa <= a; sb <= b; sc <= c; end end
      if (go) begin
        a <= a == 9 ? 0 : a + 1;
        if (a == 9) begin b <= b == 9 ? 0 : b + 1; if (b == 9) c <= c == 9 ? 0 : c + 1; end
      end
    end
  end
endmodule
