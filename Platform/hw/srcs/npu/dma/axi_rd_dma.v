`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 128-bit AXI4 strided 2D streaming read DMA.
//
// Features:
//   - AXI4 4 KiB burst-boundary splitting
//   - MAX_BURST = 256 beats (4096 B), MAX_OUTSTANDING = 16 read bursts in flight
//   - 32-beat FWFT output FIFO hiding short consumer stalls
//   - 2-stage AR burst calculation pipeline (AR_CALC1 -> AR_CALC2) for 150 MHz+
//   - Sticky RRESP error tracking
//////////////////////////////////////////////////////////////////////////////////

module axi_rd_dma #(
    parameter integer MAX_BURST       = 256,
    parameter integer MAX_OUTSTANDING = 16,
    parameter integer FIFO_DEPTH      = 32
) (
    input  wire         clk,
    input  wire         rst_n,

    // Command interface
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_addr,
    input  wire [23:0]  cmd_row_beats,
    input  wire [31:0]  cmd_row_stride,
    input  wire [15:0]  cmd_num_rows,

    // Streaming data output (FWFT)
    output wire         out_valid,
    output wire [127:0] out_data,
    input  wire         out_ready,

    // Status
    output wire         busy_o,
    output wire         axi_active_o,
    output reg          err_o,

    // AXI4 Read Address channel
    output reg  [31:0]  M_AXI_ARADDR,
    output reg  [7:0]   M_AXI_ARLEN,
    output wire [2:0]   M_AXI_ARSIZE,
    output wire [1:0]   M_AXI_ARBURST,
    output wire         M_AXI_ARLOCK,
    output wire [3:0]   M_AXI_ARCACHE,
    output wire [2:0]   M_AXI_ARPROT,
    output wire [3:0]   M_AXI_ARQOS,
    output wire [15:0]  M_AXI_ARUSER,
    output reg          M_AXI_ARVALID,
    input  wire         M_AXI_ARREADY,

    // AXI4 Read Data channel
    input  wire [3:0]   M_AXI_RID,
    input  wire [127:0] M_AXI_RDATA,
    input  wire [1:0]   M_AXI_RRESP,
    input  wire         M_AXI_RLAST,
    input  wire         M_AXI_RVALID,
    output wire         M_AXI_RREADY
);

    // Unused sideband warning suppressor
    wire _unused_rid = ^M_AXI_RID;

    // Constant AXI4 attributes (16B INCR, normal non-cacheable bufferable)
    assign M_AXI_ARSIZE  = 3'b100;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam [1:0] AR_IDLE  = 2'd0;
    localparam [1:0] AR_CALC1 = 2'd1;
    localparam [1:0] AR_CALC2 = 2'd2;
    localparam [1:0] AR_SEND  = 2'd3;
    reg        ar_calc_phase;

    reg [1:0]  ar_state;
    reg [31:0] cur_addr;
    reg [31:0] row_addr;
    reg [31:0] row_stride_r;
    reg [23:0] row_beats_r;
    reg [23:0] row_rem;
    reg [15:0] rows_rem;
    reg [8:0]  beats_to_4k_r;
    reg [8:0]  rem_capped_r;
    reg [8:0]  next_burst_r;
    reg [8:0]  burst_beats_r;
    reg [4:0]  outstanding;

    wire fifo_full;
    wire fifo_empty;
    wire [$clog2(FIFO_DEPTH):0] fifo_count;

    wire ar_fire     = M_AXI_ARVALID && M_AXI_ARREADY;
    wire r_fire      = M_AXI_RVALID && M_AXI_RREADY;
    wire r_last_fire = r_fire && M_AXI_RLAST;

    sync_fifo #(
        .WIDTH(128),
        .DEPTH(FIFO_DEPTH)
    ) u_rd_fifo (
        .clk    (clk),
        .rst_n  (rst_n),
        .clear  (1'b0),
        .wr_en  (r_fire),
        .wr_data(M_AXI_RDATA),
        .full   (fifo_full),
        .rd_en  (out_ready),
        .rd_data(out_data),
        .empty  (fifo_empty),
        .count  (fifo_count)
    );

    // Suppress unused counter wire
    wire _unused_fcnt = ^fifo_count;

    assign M_AXI_RREADY = !fifo_full;
    assign out_valid    = !fifo_empty;

    assign axi_active_o = (ar_state != AR_IDLE) || (outstanding != 5'd0);
    assign busy_o       = axi_active_o || !fifo_empty;
    assign cmd_ready    = !busy_o;

    // 4 KiB boundary calculation for cur_addr (16B-aligned, 1..256 beats, 2-stage registered)
    wire [8:0] beats_to_4k   = 9'd256 - {1'b0, cur_addr[11:4]};
    wire [8:0] max_b         = MAX_BURST[8:0];
    wire [8:0] rem_capped    = (row_rem > {15'd0, max_b}) ? max_b : row_rem[8:0];
    wire [8:0] next_burst_c  = (rem_capped_r > beats_to_4k_r) ? beats_to_4k_r : rem_capped_r;
    wire [8:0] next_burst_m1 = next_burst_r - 9'd1;

    wire can_issue_ar = (outstanding < MAX_OUTSTANDING[4:0]);

    always @(posedge clk) begin
        if (!rst_n) begin
            ar_state      <= AR_IDLE;
            ar_calc_phase <= 1'b0;
            cur_addr      <= 32'd0;
            row_addr      <= 32'd0;
            row_stride_r  <= 32'd0;
            row_beats_r   <= 24'd0;
            row_rem       <= 24'd0;
            rows_rem      <= 16'd0;
            beats_to_4k_r <= 9'd0;
            rem_capped_r  <= 9'd0;
            next_burst_r  <= 9'd0;
            burst_beats_r <= 9'd0;
            outstanding   <= 5'd0;
            err_o         <= 1'b0;
            M_AXI_ARADDR  <= 32'd0;
            M_AXI_ARLEN   <= 8'd0;
            M_AXI_ARVALID <= 1'b0;
        end else begin
            // Track outstanding read bursts
            case ({ar_fire, r_last_fire})
                2'b10:   outstanding <= outstanding + 5'd1;
                2'b01:   outstanding <= outstanding - 5'd1;
                default: outstanding <= outstanding;
            endcase

            // Sticky read error flag
            if (r_fire && (M_AXI_RRESP != 2'b00)) begin
                err_o <= 1'b1;
            end

            case (ar_state)
                AR_IDLE: begin
                    M_AXI_ARVALID <= 1'b0;
                    if (cmd_valid && cmd_ready) begin
                        err_o <= 1'b0;
                        if (cmd_row_beats != 24'd0 && cmd_num_rows != 16'd0) begin
                            cur_addr     <= cmd_addr;
                            row_addr     <= cmd_addr;
                            row_stride_r <= cmd_row_stride;
                            row_beats_r  <= cmd_row_beats;
                            row_rem      <= cmd_row_beats;
                            rows_rem     <= cmd_num_rows;
                            ar_calc_phase <= 1'b0;
                            ar_state      <= AR_CALC1;
                        end
                    end
                end

                AR_CALC1: begin
                    if (!ar_calc_phase) begin
                        beats_to_4k_r <= beats_to_4k;
                        rem_capped_r  <= rem_capped;
                        ar_calc_phase <= 1'b1;
                    end else begin
                        next_burst_r  <= next_burst_c;
                        ar_calc_phase <= 1'b0;
                        ar_state      <= AR_CALC2;
                    end
                end

                AR_CALC2: begin
                    if (can_issue_ar) begin
                        M_AXI_ARADDR  <= cur_addr;
                        M_AXI_ARLEN   <= next_burst_m1[7:0];
                        M_AXI_ARVALID <= 1'b1;
                        burst_beats_r <= next_burst_r;
                        ar_state      <= AR_SEND;
                    end
                end

                AR_SEND: begin
                    if (ar_fire) begin
                        M_AXI_ARVALID <= 1'b0;
                        if (row_rem > {15'd0, burst_beats_r}) begin
                            row_rem  <= row_rem - {15'd0, burst_beats_r};
                            cur_addr <= cur_addr + {19'd0, burst_beats_r, 4'b0000};
                            ar_state <= AR_CALC1;
                        end else if (rows_rem > 16'd1) begin
                            rows_rem <= rows_rem - 16'd1;
                            row_addr <= row_addr + row_stride_r;
                            cur_addr <= row_addr + row_stride_r;
                            row_rem  <= row_beats_r;
                            ar_state <= AR_CALC1;
                        end else begin
                            rows_rem <= 16'd0;
                            row_rem  <= 24'd0;
                            ar_state <= AR_IDLE;
                        end
                    end
                end

                default: begin
                    ar_state      <= AR_IDLE;
                    M_AXI_ARVALID <= 1'b0;
                end
            endcase
        end
    end

endmodule
