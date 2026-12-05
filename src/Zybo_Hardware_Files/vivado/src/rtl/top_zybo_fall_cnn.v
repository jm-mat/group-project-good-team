`timescale 1ns / 1ps

module top_zybo_fall_cnn (
    input  wire       sys_clk_125,
    input  wire       rst_btn,
    input  wire       uart_rx_i,
    output wire       uart_tx_o,
    output wire [3:0] led
);

    wire        input_image_ce0;
    wire [9:0]  input_image_address0;
    wire [7:0]  input_image_q0;

    wire        class_scores_ce0;
    wire        class_scores_we0;
    wire [1:0]  class_scores_address0;
    wire [31:0] class_scores_d0;

    wire ap_start;
    wire ap_done;
    wire ap_idle;
    wire ap_ready;

    fall_cnn_0 u_fall_cnn (
        .input_image_ce0      (input_image_ce0),
        .class_scores_ce0     (class_scores_ce0),
        .class_scores_we0     (class_scores_we0),
        .ap_clk               (sys_clk_125),
        .ap_rst               (rst_btn),
        .ap_done              (ap_done),
        .ap_idle              (ap_idle),
        .ap_ready             (ap_ready),
        .ap_start             (ap_start),
        .input_image_address0 (input_image_address0),
        .input_image_q0       (input_image_q0),
        .class_scores_address0(class_scores_address0),
        .class_scores_d0      (class_scores_d0)
    );

    glue_logic_zybo_fall_cnn u_glue (
        .clk                  (sys_clk_125),
        .rst                  (rst_btn),
        .uart_rx              (uart_rx_i),
        .uart_tx              (uart_tx_o),
        .led                  (led),
        .input_image_ce0      (input_image_ce0),
        .input_image_address0 (input_image_address0),
        .input_image_q0       (input_image_q0),
        .class_scores_ce0     (class_scores_ce0),
        .class_scores_we0     (class_scores_we0),
        .class_scores_address0(class_scores_address0),
        .class_scores_d0      (class_scores_d0),
        .ap_start             (ap_start),
        .ap_done              (ap_done)
    );

endmodule
