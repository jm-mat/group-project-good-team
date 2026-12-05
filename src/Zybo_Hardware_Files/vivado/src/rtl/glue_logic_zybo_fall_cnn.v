`timescale 1ns / 1ps

module glue_logic_zybo_fall_cnn (
    input  wire        clk,
    input  wire        rst,
    input  wire        uart_rx,
    output wire        uart_tx,
    output wire [3:0]  led,

    input  wire        input_image_ce0,
    input  wire [9:0]  input_image_address0,
    output wire [7:0]  input_image_q0,

    input  wire        class_scores_ce0,
    input  wire        class_scores_we0,
    input  wire [1:0]  class_scores_address0,
    input  wire [31:0] class_scores_d0,

    output wire        ap_start,
    input  wire        ap_done
);

    localparam integer CLK_FREQ = 100_000_000;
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

    frame_buffer_zybo u_fb (
        .clk              (clk),
        .rst              (rst),
        .rx_byte          (rx_byte),
        .rx_valid         (rx_valid),
        .read_enable      (input_image_ce0),
        .read_address     (input_image_address0),
        .read_data        (input_image_q0),
        .frame_ready_raw  (frame_ready_raw)
    );

    wire nn_busy;
    wire frame_ready = frame_ready_raw & ~nn_busy;

    wire [31:0] score0;
    wire [31:0] score1;
    wire [31:0] score2;

    score_latch u_score_latch (
        .clk       (clk),
        .rst       (rst),
        .ce        (class_scores_ce0),
        .we        (class_scores_we0),
        .address   (class_scores_address0),
        .data      (class_scores_d0),
        .score0    (score0),
        .score1    (score1),
        .score2    (score2)
    );

    wire [1:0] pred_class;
    argmax_zybo u_argmax (
        .out0       (score0),
        .out1       (score1),
        .out2       (score2),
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

    assign led[0] = (pred_class_latched == 2'd0);
    assign led[1] = (pred_class_latched == 2'd1);
    assign led[2] = (pred_class_latched == 2'd2);
    assign led[3] = nn_busy;

endmodule

module score_latch (
    input  wire        clk,
    input  wire        rst,
    input  wire        ce,
    input  wire        we,
    input  wire [1:0]  address,
    input  wire [31:0] data,
    output reg  [31:0] score0,
    output reg  [31:0] score1,
    output reg  [31:0] score2
);
    always @(posedge clk) begin
        if (rst) begin
            score0 <= 32'd0;
            score1 <= 32'd0;
            score2 <= 32'd0;
        end else if (ce && we) begin
            case (address)
                2'd0: score0 <= data;
                2'd1: score1 <= data;
                2'd2: score2 <= data;
                default: begin end
            endcase
        end
    end
endmodule
