`timescale 1ns / 1ps

// AXI4-Lite control and image-buffer bridge for the existing fall_cnn_0 IP.
//
// Register map:
//   0x000  CONTROL       bit 0: write 1 to start inference
//   0x004  STATUS        bit 0: done, bit 1: busy
//   0x008  PREDICTION    0=irrelevant, 1=safe, 2=unsafe
//   0x00C  SCORE0        signed 32-bit score
//   0x010  SCORE1        signed 32-bit score
//   0x014  SCORE2        signed 32-bit score
//   0x100-0x4FC IMAGE     1024 bytes, packed four pixels per AXI word
//
// The input image read path is synchronous. This matches the HLS-generated
// memory interface, which expects the memory output one clock after the
// address and chip-enable signals are asserted.

module fall_cnn_axi_bridge #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 12
)(
    input  wire                                S_AXI_ACLK,
    input  wire                                S_AXI_ARESETN,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWADDR" *)
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]       S_AXI_AWADDR,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWPROT" *)
    input  wire [2:0]                          S_AXI_AWPROT,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWVALID" *)
    input  wire                                S_AXI_AWVALID,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI AWREADY" *)
    output wire                                S_AXI_AWREADY,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WDATA" *)
    input  wire [C_S_AXI_DATA_WIDTH-1:0]       S_AXI_WDATA,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WSTRB" *)
    input wire [(C_S_AXI_DATA_WIDTH/8)-1:0]    S_AXI_WSTRB,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WVALID" *)
    input wire                                 S_AXI_WVALID,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI WREADY" *)
    output wire                                S_AXI_WREADY,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BRESP" *)
    output reg [1:0]                           S_AXI_BRESP,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BVALID" *)
    output reg                                 S_AXI_BVALID,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI BREADY" *)
    input wire                                 S_AXI_BREADY,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARADDR" *)
    input wire [C_S_AXI_ADDR_WIDTH-1:0]         S_AXI_ARADDR,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARPROT" *)
    input wire [2:0]                            S_AXI_ARPROT,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARVALID" *)
    input wire                                  S_AXI_ARVALID,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI ARREADY" *)
    output wire                                 S_AXI_ARREADY,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RDATA" *)
    output reg [C_S_AXI_DATA_WIDTH-1:0]         S_AXI_RDATA,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RRESP" *)
    output reg [1:0]                            S_AXI_RRESP,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RVALID" *)
    output reg                                  S_AXI_RVALID,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 S_AXI RREADY" *)
    input wire                                  S_AXI_RREADY,

    // Existing fall_cnn_0 control interface.
    output reg                                  cnn_ap_start,
    output wire                                 cnn_ap_rst,
    input wire                                  cnn_ap_done,

    // Existing fall_cnn_0 input_image memory interface.
    input wire                                  cnn_input_image_ce0,
    input wire [9:0]                            cnn_input_image_address0,
    output wire [7:0]                           cnn_input_image_q0,

    // Existing fall_cnn_0 class_scores memory-write interface.
    input wire                                  cnn_class_scores_ce0,
    input wire                                  cnn_class_scores_we0,
    input wire [1:0]                            cnn_class_scores_address0,
    input wire [31:0]                           cnn_class_scores_d0
);

    localparam integer IMAGE_BYTES = 1024;

    /*
     * Image storage.

     * The AXI side writes four pixels at a time.
     * The HLS side reads one pixel at a time.
     */
    reg [7:0] image_memory [0:IMAGE_BYTES-1];

    /*
     * Registered HLS memory output.

     * This is required because the HLS-generated memory model uses a
     * synchronous read:
     *
     *     address/ce at clock N
     *     data output at clock N+1
     */
    reg [7:0] cnn_input_image_q0_reg;

    /*
     * Captured CNN class scores.
     */
    reg signed [31:0] score0;
    reg signed [31:0] score1;
    reg signed [31:0] score2;

    /*
     * Inference status.
     */
    reg done_reg;
    reg busy_reg;

    /*
     * AXI write channel state.
     */
    reg aw_pending;
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_reg;

    reg w_pending;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_reg;
    reg [(C_S_AXI_DATA_WIDTH/8)-1:0] wstrb_reg;

    /*
     * AXI read channel state.
     */
    reg [C_S_AXI_ADDR_WIDTH-1:0] araddr_reg;

    /*
     * S_AXI_ARESETN is active-low.
     * The HLS ap_rst input is active-high.
     */
    wire reset_active = !S_AXI_ARESETN;

    assign cnn_ap_rst = reset_active;

    /*
     * AXI ready signals.
     */
    assign S_AXI_AWREADY =
        !aw_pending && !S_AXI_BVALID;

    assign S_AXI_WREADY =
        !w_pending && !S_AXI_BVALID;

    assign S_AXI_ARREADY =
        !S_AXI_RVALID;

    /*
     * Decode an AXI image-buffer write.

     * Image addresses are:
     *
     *     0x100 through 0x4FC
     */
    wire image_word_write =
        (awaddr_reg >= 12'h100) &&
        (awaddr_reg < 12'h500);

    /*
     * Convert the AXI word address into a byte address.
     */
    wire [7:0] image_word_index =
        awaddr_reg[9:2] - 8'd64;

    wire [9:0] image_byte_base =
        {image_word_index, 2'b00};

    /*
     * Synchronous HLS input-image read output.
     */
    assign cnn_input_image_q0 =
        cnn_input_image_q0_reg;

    /*
     * Convert the captured scores into the predicted class.

     * Class mapping:
     *
     *     0 = irrelevant
     *     1 = safe
     *     2 = unsafe
     */
    wire [1:0] predicted_class =
        (score0 >= score1 && score0 >= score2) ? 2'd0 :
        (score1 >= score2)                    ? 2'd1 :
                                                 2'd2;

    /*
     * AXI read-register function.
     */
    function automatic [31:0] read_register;

        input [C_S_AXI_ADDR_WIDTH-1:0] address;

        integer read_index;

        begin
            read_register = 32'd0;

            case (address[11:2])

                /*
                 * CONTROL register.
                 */
                10'h000: begin
                    read_register[1:0] =
                        {busy_reg, done_reg};
                end

                /*
                 * STATUS register.
                 */
                10'h001: begin
                    read_register[1:0] =
                        {busy_reg, done_reg};
                end

                /*
                 * PREDICTION register.
                 */
                10'h002: begin
                    read_register[1:0] =
                        predicted_class;
                end

                /*
                 * Signed CNN scores.
                 */
                10'h003: begin
                    read_register =
                        score0;
                end

                10'h004: begin
                    read_register =
                        score1;
                end

                10'h005: begin
                    read_register =
                        score2;
                end

                /*
                 * Read back the image buffer.
                 */
                default: begin
                    if ((address >= 12'h100) &&
                        (address < 12'h500)) begin

                        read_index =
                            (address[9:2] - 8'd64) * 4;

                        read_register = {
                            image_memory[read_index + 3],
                            image_memory[read_index + 2],
                            image_memory[read_index + 1],
                            image_memory[read_index + 0]
                        };
                    end
                end

            endcase
        end

    endfunction

    integer i;

    /*
     * Main AXI, HLS-control, image-memory, and score-capture process.
     */
    always @(posedge S_AXI_ACLK) begin

        if (reset_active) begin

            /*
             * AXI response state.
             */
            S_AXI_BRESP  <= 2'b00;
            S_AXI_BVALID <= 1'b0;

            S_AXI_RDATA  <= 32'd0;
            S_AXI_RRESP  <= 2'b00;
            S_AXI_RVALID <= 1'b0;

            /*
             * AXI write state.
             */
            aw_pending <= 1'b0;
            awaddr_reg <=
                {C_S_AXI_ADDR_WIDTH{1'b0}};

            w_pending <= 1'b0;
            wdata_reg <= 32'd0;
            wstrb_reg <= 4'd0;

            /*
             * AXI read state.
             */
            araddr_reg <=
                {C_S_AXI_ADDR_WIDTH{1'b0}};

            /*
             * CNN control state.
             */
            cnn_ap_start <= 1'b0;
            done_reg     <= 1'b0;
            busy_reg     <= 1'b0;

            /*
             * Registered HLS input-image output.
             */
            cnn_input_image_q0_reg <= 8'd0;

            /*
             * CNN scores.
             */
            score0 <= 32'sd0;
            score1 <= 32'sd0;
            score2 <= 32'sd0;

            /*
             * Clear the image buffer.
             */
            for (i = 0; i < IMAGE_BYTES; i = i + 1) begin
                image_memory[i] <= 8'd0;
            end

        end else begin

            /*
             * cnn_ap_start is a one-clock pulse.
             */
            cnn_ap_start <= 1'b0;

            /*
             * Synchronous HLS input-image memory read.

             * The address and chip-enable are sampled on this clock edge.
             * The selected image byte is presented to the HLS block after
             * the clock edge through cnn_input_image_q0_reg.
             */
            if (cnn_input_image_ce0) begin
                cnn_input_image_q0_reg <=
                    image_memory[cnn_input_image_address0];
            end

            /*
             * Capture an AXI write address.
             */
            if (S_AXI_AWVALID && S_AXI_AWREADY) begin
                aw_pending <= 1'b1;
                awaddr_reg <= S_AXI_AWADDR;
            end

            /*
             * Capture an AXI write payload.
             */
            if (S_AXI_WVALID && S_AXI_WREADY) begin
                w_pending <= 1'b1;
                wdata_reg  <= S_AXI_WDATA;
                wstrb_reg  <= S_AXI_WSTRB;
            end

            /*
             * Process a complete AXI write once both the address and data
             * have been received.
             */
            if (aw_pending &&
                w_pending &&
                !S_AXI_BVALID) begin

                aw_pending <= 1'b0;
                w_pending  <= 1'b0;

                S_AXI_BVALID <= 1'b1;
                S_AXI_BRESP  <= 2'b00;

                /*
                 * CONTROL register write.
                 */
                if (awaddr_reg[11:0] == 12'h000) begin

                    if (wdata_reg[0]) begin
                        cnn_ap_start <= 1'b1;
                        done_reg     <= 1'b0;
                        busy_reg     <= 1'b1;
                    end

                end else if (image_word_write) begin

                    /*
                     * Store each valid byte according to WSTRB.
                     */
                    if (wstrb_reg[0]) begin
                        image_memory[image_byte_base + 0] <=
                            wdata_reg[7:0];
                    end

                    if (wstrb_reg[1]) begin
                        image_memory[image_byte_base + 1] <=
                            wdata_reg[15:8];
                    end

                    if (wstrb_reg[2]) begin
                        image_memory[image_byte_base + 2] <=
                            wdata_reg[23:16];
                    end

                    if (wstrb_reg[3]) begin
                        image_memory[image_byte_base + 3] <=
                            wdata_reg[31:24];
                    end
                end
            end

            /*
             * Complete an AXI write response.
             */
            if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            /*
             * Process an AXI read request.
             */
            if (S_AXI_ARVALID && S_AXI_ARREADY) begin
                araddr_reg   <= S_AXI_ARADDR;
                S_AXI_RDATA  <= read_register(S_AXI_ARADDR);
                S_AXI_RRESP  <= 2'b00;
                S_AXI_RVALID <= 1'b1;
            end

            /*
             * Complete an AXI read response.
             */
            if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end

            /*
             * Capture HLS class-score writes.
             */
            if (cnn_class_scores_ce0 &&
                cnn_class_scores_we0) begin

                case (cnn_class_scores_address0)

                    2'd0: begin
                        score0 <= cnn_class_scores_d0;
                    end

                    2'd1: begin
                        score1 <= cnn_class_scores_d0;
                    end

                    2'd2: begin
                        score2 <= cnn_class_scores_d0;
                    end

                    default: begin
                    end

                endcase
            end

            /*
             * Mark inference complete when HLS asserts ap_done.
             */
            if (cnn_ap_done) begin
                done_reg <= 1'b1;
                busy_reg <= 1'b0;
            end

        end
    end

endmodule