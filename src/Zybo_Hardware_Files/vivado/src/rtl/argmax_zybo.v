`timescale 1ns / 1ps

module argmax_zybo (
    input  wire signed [31:0] out0,
    input  wire signed [31:0] out1,
    input  wire signed [31:0] out2,
    output reg        [1:0]   pred_class
);
    always @(*) begin
        if ((out0 >= out1) && (out0 >= out2))
            pred_class = 2'd0;
        else if (out1 >= out2)
            pred_class = 2'd1;
        else
            pred_class = 2'd2;
    end
endmodule
