`timescale 1ns / 1ps

// Zybo Z7-20 top level for the PL-only version of the design.
//
// The Zybo provides a 125 MHz PL clock.  The uart_rx_i/uart_tx_o ports are
// PL-level UART signals; they must be connected to a PMOD/external UART or to
// another PL-accessible serial interface.  The onboard USB-UART bridge is
// connected to the Zynq PS UART, so it cannot be connected directly to these
// custom UART modules by XDC alone.
module top_zybo (
    input  wire       sys_clk_125,  // Zybo Z7 PL clock, 125 MHz
    input  wire       rst_btn,      // active-high reset
    input  wire       uart_rx_i,
    output wire       uart_tx_o,
    output wire [3:0] led          // Zybo user LEDs, active high
);

    // HLS neural-network interface.
    wire [10239:0] input_1_V;
    wire            input_1_V_ap_vld;
    wire            ap_start;
    wire            ap_done;
    wire [23:0]     out0;
    wire [23:0]     out1;
    wire [23:0]     out2;

    myproject_0 nn_inst (
        .ap_clk                  (sys_clk_125),
        .ap_rst                  (rst_btn),
        .ap_start                (ap_start),
        .ap_done                 (ap_done),
        .ap_ready                (),
        .ap_idle                 (),
        .input_1_V               (input_1_V),
        .input_1_V_ap_vld        (input_1_V_ap_vld),
        .layer8_out_0_V          (out0),
        .layer8_out_0_V_ap_vld   (),
        .layer8_out_1_V          (out1),
        .layer8_out_1_V_ap_vld   (),
        .layer8_out_2_V          (out2),
        .layer8_out_2_V_ap_vld   ()
    );

    glue_logic_zybo glue_inst (
        .clk             (sys_clk_125),
        .rst             (rst_btn),
        .uart_rx         (uart_rx_i),
        .uart_tx         (uart_tx_o),
        .led             (led),
        .input_1_V       (input_1_V),
        .input_1_V_ap_vld(input_1_V_ap_vld),
        .ap_start        (ap_start),
        .ap_done         (ap_done),
        .out0            (out0),
        .out1            (out1),
        .out2            (out2)
    );
endmodule
