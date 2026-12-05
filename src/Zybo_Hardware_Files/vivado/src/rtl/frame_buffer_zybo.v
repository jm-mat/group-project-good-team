`timescale 1ns / 1ps

module frame_buffer_zybo (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] rx_byte,
    input  wire       rx_valid,
    input  wire       read_enable,
    input  wire [9:0] read_address,
    output wire [7:0] read_data,
    output reg        frame_ready_raw
);
    reg [7:0] mem [0:1023];
    reg [9:0] count;

    assign read_data = read_enable ? mem[read_address] : 8'd0;

    always @(posedge clk) begin
        if (rst) begin
            count           <= 10'd0;
            frame_ready_raw <= 1'b0;
        end else begin
            frame_ready_raw <= 1'b0;

            if (rx_valid) begin
                mem[count] <= rx_byte;
                if (count == 10'd1023) begin
                    count           <= 10'd0;
                    frame_ready_raw <= 1'b1;
                end else begin
                    count <= count + 10'd1;
                end
            end
        end
    end
endmodule
