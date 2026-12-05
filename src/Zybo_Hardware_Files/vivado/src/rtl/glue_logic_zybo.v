`timescale 1ns / 1ps

// Connects the UART, frame buffer, neural-network controller, argmax, and
// Zybo LED status output for the PL-only design.
module glue_logic_zybo (
    input  wire          clk,
    input  wire          rst,
    input  wire          uart_rx,
    output wire          uart_tx,
    output wire [3:0]    led,

    output wire [10239:0] input_1_V,
    output wire            input_1_V_ap_vld,
    output wire            ap_start,
    input  wire            ap_done,
    input  wire [23:0]     out0,
    input  wire [23:0]     out1,
    input  wire [23:0]     out2
);

    localparam integer CLK_FREQ = 125_000_000;
    localparam integer BAUD     = 115_200;

    wire [7:0] rx_byte;
    wire       rx_valid;

    uart_rx #(
        .CLK_FREQ(CLK_FREQ),
        .BAUD    (BAUD)
    ) u_rx (
        .clk  (clk),
        .rst  (rst),
        .rx   (uart_rx),
        .data (rx_byte),
        .valid(rx_valid)
    );

    wire frame_ready_raw;

    frame_buffer u_fb (
        .clk            (clk),
        .rst            (rst),
        .rx_byte        (rx_byte),
        .rx_valid       (rx_valid),
        .input_vector   (input_1_V),
        .frame_ready_raw(frame_ready_raw)
    );

    wire nn_busy;
    wire frame_ready = frame_ready_raw & ~nn_busy;

    reg input_valid_reg;
    always @(posedge clk) begin
        if (rst)
            input_valid_reg <= 1'b0;
        else if (frame_ready)
            input_valid_reg <= 1'b1;
        else if (ap_start)
            input_valid_reg <= 1'b0;
    end
    assign input_1_V_ap_vld = input_valid_reg;

    wire [1:0] pred_class;
    argmax u_argmax (
        .out0       ({1'b0, out0}),
        .out1       ({1'b0, out1}),
        .out2       ({1'b0, out2}),
        .pred_class (pred_class)
    );

    wire       tx_start;
    wire [7:0] tx_byte;
    wire       tx_busy;

    uart_tx #(
        .CLK_FREQ(CLK_FREQ),
        .BAUD    (BAUD)
    ) u_tx (
        .clk  (clk),
        .rst  (rst),
        .start(tx_start),
        .data (tx_byte),
        .tx   (uart_tx),
        .busy (tx_busy)
    );

    wire [1:0] pred_class_latched;

    nn_controller u_ctrl (
        .clk                (clk),
        .rst                (rst),
        .frame_ready        (frame_ready),
        .ap_start           (ap_start),
        .ap_done            (ap_done),
        .pred_class_in      (pred_class),
        .pred_class_latched (pred_class_latched),
        .tx_start           (tx_start),
        .tx_byte            (tx_byte),
        .tx_busy            (tx_busy),
        .nn_busy            (nn_busy)
    );

    // One-hot class display:
    // LED0 = class 0, LED1 = class 1, LED2 = class 2.
    // LED3 = neural-network busy/status indicator.
    reg [2:0] class_leds;
    always @(*) begin
        case (pred_class_latched)
            2'd0:    class_leds = 3'b001;
            2'd1:    class_leds = 3'b010;
            2'd2:    class_leds = 3'b100;
            default: class_leds = 3'b000;
        endcase
    end

    assign led[2:0] = class_leds;
    assign led[3]   = nn_busy;

endmodule
