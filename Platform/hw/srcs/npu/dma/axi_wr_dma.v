`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 128-bit AXI4 streaming write DMA.
//
// Features:
//   - 32-beat (128-bit data + 16-bit WSTRB) internal FIFO
//   - Deadlock-free burst gating: waits until fifo_count >= burst_beats (<= 32)
//   - 2-stage AW burst calculation pipeline (ST_CALC1 -> ST_CALC2) for 150 MHz+
//   - AXI4 4 KiB burst-boundary splitting
//   - Tail WSTRB mask support
//   - Sticky BRESP error tracking
//////////////////////////////////////////////////////////////////////////////////

module axi_wr_dma #(
    parameter integer MAX_BURST       = 32,
    parameter integer MAX_OUTSTANDING = 8,
    parameter integer FIFO_DEPTH      = 32
) (
    input  wire         clk,
    input  wire         rst_n,

    // Command interface
    input  wire         cmd_valid,
    output wire         cmd_ready,
    input  wire [31:0]  cmd_addr,
    input  wire [23:0]  cmd_total_beats,

    // Streaming data input (data + byte strobes)
    input  wire         in_valid,
    output wire         in_ready,
    input  wire [127:0] in_data,
    input  wire [15:0]  in_strb,

    // Status
    output wire         busy_o,
    output reg          err_o,

    // AXI4 Write Address channel
    output reg  [31:0]  M_AXI_AWADDR,
    output reg  [7:0]   M_AXI_AWLEN,
    output wire [2:0]   M_AXI_AWSIZE,
    output wire [1:0]   M_AXI_AWBURST,
    output wire         M_AXI_AWLOCK,
    output wire [3:0]   M_AXI_AWCACHE,
    output wire [2:0]   M_AXI_AWPROT,
    output wire [3:0]   M_AXI_AWQOS,
    output wire [15:0]  M_AXI_AWUSER,
    output reg          M_AXI_AWVALID,
    input  wire         M_AXI_AWREADY,

    // AXI4 Write Data channel
    output wire [127:0] M_AXI_WDATA,
    output wire [15:0]  M_AXI_WSTRB,
    output wire         M_AXI_WLAST,
    output wire         M_AXI_WVALID,
    input  wire         M_AXI_WREADY,

    // AXI4 Write Response channel
    input  wire [1:0]   M_AXI_BRESP,
    input  wire         M_AXI_BVALID,
    output wire         M_AXI_BREADY
);

    // Constant AXI4 attributes (16B INCR, normal non-cacheable bufferable)
    assign M_AXI_AWSIZE  = 3'b100;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_BREADY  = 1'b1;

    localparam [2:0] ST_IDLE   = 3'd0;
    localparam [2:0] ST_CALC1  = 3'd1;
    localparam [2:0] ST_CALC2  = 3'd2;
    localparam [2:0] ST_AW     = 3'd3;
    localparam [2:0] ST_W      = 3'd4;
    localparam [2:0] ST_WAIT_B = 3'd5;

    reg [2:0]  state;
    reg [31:0] cur_addr;
    reg [23:0] rem_beats;
    reg [5:0]  next_burst_r;
    reg [5:0]  burst_beats_r;
    reg [5:0]  w_rem;
    reg [4:0]  b_outstanding;

    wire fifo_full;
    wire fifo_empty;
    wire [143:0] fifo_rd_data;
    wire [$clog2(FIFO_DEPTH):0] fifo_count;

    wire aw_fire = M_AXI_AWVALID && M_AXI_AWREADY;
    wire w_fire  = M_AXI_WVALID  && M_AXI_WREADY;
    wire b_fire  = M_AXI_BVALID  && M_AXI_BREADY;

    wire in_accept = in_valid && in_ready;

    sync_fifo #(
        .WIDTH(144),
        .DEPTH(FIFO_DEPTH)
    ) u_wr_fifo (
        .clk    (clk),
        .rst_n  (rst_n),
        .clear  (1'b0),
        .wr_en  (in_accept),
        .wr_data({in_strb, in_data}),
        .full   (fifo_full),
        .rd_en  (w_fire),
        .rd_data(fifo_rd_data),
        .empty  (fifo_empty),
        .count  (fifo_count)
    );

    assign in_ready     = !fifo_full && (state != ST_IDLE) && (state != ST_WAIT_B);
    assign M_AXI_WVALID = (state == ST_W) && !fifo_empty;
    assign M_AXI_WDATA  = fifo_rd_data[127:0];
    assign M_AXI_WSTRB  = fifo_rd_data[143:128];
    assign M_AXI_WLAST  = (state == ST_W) && (w_rem == 6'd1);

    assign busy_o    = (state != ST_IDLE);
    assign cmd_ready = (state == ST_IDLE);

    // 4 KiB boundary calculation (MAX_BURST <= 32 fits inside 32-beat FIFO)
    wire [8:0] beats_to_4k   = 9'd256 - {1'b0, cur_addr[11:4]};
    wire [8:0] max_b         = MAX_BURST[8:0];
    wire [8:0] rem_capped    = (rem_beats > {15'd0, max_b}) ? max_b : rem_beats[8:0];
    wire [8:0] next_burst    = (rem_capped > beats_to_4k) ? beats_to_4k : rem_capped;
    wire [7:0] next_burst_m1 = {2'b00, next_burst_r} - 8'd1;

    wire can_issue_aw = (b_outstanding < MAX_OUTSTANDING[4:0]);
    wire fifo_ready   = (fifo_count >= next_burst_r);

    always @(posedge clk) begin
        if (!rst_n) begin
            state         <= ST_IDLE;
            cur_addr      <= 32'd0;
            rem_beats     <= 24'd0;
            next_burst_r  <= 6'd0;
            burst_beats_r <= 6'd0;
            w_rem         <= 6'd0;
            b_outstanding <= 5'd0;
            err_o         <= 1'b0;
            M_AXI_AWADDR  <= 32'd0;
            M_AXI_AWLEN   <= 8'd0;
            M_AXI_AWVALID <= 1'b0;
        end else begin
            // Track outstanding write responses
            case ({aw_fire, b_fire})
                2'b10:   b_outstanding <= b_outstanding + 5'd1;
                2'b01:   b_outstanding <= b_outstanding - 5'd1;
                default: b_outstanding <= b_outstanding;
            endcase

            // Sticky write error flag
            if (b_fire && (M_AXI_BRESP != 2'b00)) begin
                err_o <= 1'b1;
            end

            case (state)
                ST_IDLE: begin
                    M_AXI_AWVALID <= 1'b0;
                    if (cmd_valid && cmd_ready) begin
                        err_o <= 1'b0;
                        if (cmd_total_beats != 24'd0) begin
                            cur_addr  <= cmd_addr;
                            rem_beats <= cmd_total_beats;
                            state     <= ST_CALC1;
                        end
                    end
                end

                ST_CALC1: begin
                    next_burst_r <= next_burst[5:0];
                    state        <= ST_CALC2;
                end

                ST_CALC2: begin
                    if (can_issue_aw && fifo_ready) begin
                        M_AXI_AWADDR  <= cur_addr;
                        M_AXI_AWLEN   <= next_burst_m1;
                        M_AXI_AWVALID <= 1'b1;
                        burst_beats_r <= next_burst_r;
                        state         <= ST_AW;
                    end
                end

                ST_AW: begin
                    if (aw_fire) begin
                        M_AXI_AWVALID <= 1'b0;
                        w_rem         <= burst_beats_r;
                        rem_beats     <= rem_beats - {18'd0, burst_beats_r};
                        cur_addr      <= cur_addr + {22'd0, burst_beats_r, 4'b0000};
                        state         <= ST_W;
                    end
                end

                ST_W: begin
                    if (w_fire) begin
                        if (w_rem == 6'd1) begin
                            w_rem <= 6'd0;
                            if (rem_beats != 24'd0) begin
                                state <= ST_CALC1;
                            end else begin
                                state <= ST_WAIT_B;
                            end
                        end else begin
                            w_rem <= w_rem - 6'd1;
                        end
                    end
                end

                ST_WAIT_B: begin
                    if (b_outstanding == 5'd0) begin
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state         <= ST_IDLE;
                    M_AXI_AWVALID <= 1'b0;
                end
            endcase
        end
    end

endmodule
