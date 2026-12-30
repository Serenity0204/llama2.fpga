`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Muxes axi_rd_dma and axi_wr_dma ports across active NPU unit
// (sys_unit, linear_unit, vec_unit [read-only], attn_unit). Only one unit is active at a time.
// Includes a 1-cycle registered command slice on rd_cmd_* -> axi_rd_dma (H6) to
// break the u_dispatcher/active_unit_r -> u_rd_dma/cur_addr/CE timing path.
//////////////////////////////////////////////////////////////////////////////////

module axi_dma_arbiter (
    input  wire         clk,
    input  wire         rst_n,

    input  wire [2:0]   active_unit,

    // sys_unit read DMA client
    input  wire         sys_rd_cmd_valid,
    input  wire [31:0]  sys_rd_cmd_addr,
    input  wire [23:0]  sys_rd_cmd_row_beats,
    input  wire [31:0]  sys_rd_cmd_row_stride,
    input  wire [15:0]  sys_rd_cmd_num_rows,
    input  wire         sys_rd_out_ready,

    // linear_unit read DMA client
    input  wire         lin_rd_cmd_valid,
    input  wire [31:0]  lin_rd_cmd_addr,
    input  wire [23:0]  lin_rd_cmd_row_beats,
    input  wire [31:0]  lin_rd_cmd_row_stride,
    input  wire [15:0]  lin_rd_cmd_num_rows,
    input  wire         lin_rd_out_ready,

    // vec_unit read DMA client (read-only)
    input  wire         vec_rd_cmd_valid,
    input  wire [31:0]  vec_rd_cmd_addr,
    input  wire [23:0]  vec_rd_cmd_row_beats,
    input  wire [31:0]  vec_rd_cmd_row_stride,
    input  wire [15:0]  vec_rd_cmd_num_rows,
    input  wire         vec_rd_out_ready,

    // attn_unit read DMA client
    input  wire         attn_rd_cmd_valid,
    input  wire [31:0]  attn_rd_cmd_addr,
    input  wire [23:0]  attn_rd_cmd_row_beats,
    input  wire [31:0]  attn_rd_cmd_row_stride,
    input  wire [15:0]  attn_rd_cmd_num_rows,
    input  wire         attn_rd_out_ready,

    // Handshake / status between axi_rd_dma and units (slice-aware)
    input  wire         rd_cmd_ready_in,
    output wire         rd_cmd_ready_out,
    input  wire         rd_busy_in,
    output wire         rd_busy_out,

    // To axi_rd_dma (rd_cmd_* registered via 1-cycle slice)
    output wire         rd_cmd_valid,
    output wire [31:0]  rd_cmd_addr,
    output wire [23:0]  rd_cmd_row_beats,
    output wire [31:0]  rd_cmd_row_stride,
    output wire [15:0]  rd_cmd_num_rows,
    output reg          rd_out_ready,

    // sys_unit write DMA client
    input  wire         sys_wr_cmd_valid,
    input  wire [31:0]  sys_wr_cmd_addr,
    input  wire [23:0]  sys_wr_cmd_total_beats,
    input  wire         sys_wr_in_valid,
    input  wire [127:0] sys_wr_in_data,
    input  wire [15:0]  sys_wr_in_strb,

    // linear_unit write DMA client
    input  wire         lin_wr_cmd_valid,
    input  wire [31:0]  lin_wr_cmd_addr,
    input  wire [23:0]  lin_wr_cmd_total_beats,
    input  wire         lin_wr_in_valid,
    input  wire [127:0] lin_wr_in_data,
    input  wire [15:0]  lin_wr_in_strb,

    // attn_unit write DMA client
    input  wire         attn_wr_cmd_valid,
    input  wire [31:0]  attn_wr_cmd_addr,
    input  wire [23:0]  attn_wr_cmd_total_beats,
    input  wire         attn_wr_in_valid,
    input  wire [127:0] attn_wr_in_data,
    input  wire [15:0]  attn_wr_in_strb,

    // Handshake / status between axi_wr_dma and units (slice-aware)
    input  wire         wr_cmd_ready_in,
    output wire         wr_cmd_ready_out,
    input  wire         wr_busy_in,
    output wire         wr_busy_out,

    // To axi_wr_dma (wr_cmd_* registered via 1-cycle slice)
    output wire         wr_cmd_valid,
    output wire [31:0]  wr_cmd_addr,
    output wire [23:0]  wr_cmd_total_beats,
    output reg          wr_in_valid,
    output reg  [127:0] wr_in_data,
    output reg  [15:0]  wr_in_strb
);

    localparam [2:0] UNIT_LINEAR = 3'd4;
    localparam [2:0] UNIT_VEC    = 3'd5;
    localparam [2:0] UNIT_ATTN   = 3'd6;
    localparam [2:0] UNIT_SYS    = 3'd7;

    reg        mux_rd_cmd_valid;
    reg [31:0] mux_rd_cmd_addr;
    reg [23:0] mux_rd_cmd_row_beats;
    reg [31:0] mux_rd_cmd_row_stride;
    reg [15:0] mux_rd_cmd_num_rows;

    reg        mux_wr_cmd_valid;
    reg [31:0] mux_wr_cmd_addr;
    reg [23:0] mux_wr_cmd_total_beats;

    always @(*) begin
        mux_rd_cmd_valid      = 1'b0;
        mux_rd_cmd_addr       = 32'd0;
        mux_rd_cmd_row_beats  = 24'd0;
        mux_rd_cmd_row_stride = 32'd0;
        mux_rd_cmd_num_rows   = 16'd0;
        rd_out_ready          = 1'b0;

        mux_wr_cmd_valid       = 1'b0;
        mux_wr_cmd_addr        = 32'd0;
        mux_wr_cmd_total_beats = 24'd0;
        wr_in_valid            = 1'b0;
        wr_in_data             = 128'd0;
        wr_in_strb             = 16'd0;

        case (active_unit)
            UNIT_SYS: begin
                mux_rd_cmd_valid      = sys_rd_cmd_valid;
                mux_rd_cmd_addr       = sys_rd_cmd_addr;
                mux_rd_cmd_row_beats  = sys_rd_cmd_row_beats;
                mux_rd_cmd_row_stride = sys_rd_cmd_row_stride;
                mux_rd_cmd_num_rows   = sys_rd_cmd_num_rows;
                rd_out_ready          = sys_rd_out_ready;

                mux_wr_cmd_valid       = sys_wr_cmd_valid;
                mux_wr_cmd_addr        = sys_wr_cmd_addr;
                mux_wr_cmd_total_beats = sys_wr_cmd_total_beats;
                wr_in_valid            = sys_wr_in_valid;
                wr_in_data             = sys_wr_in_data;
                wr_in_strb             = sys_wr_in_strb;
            end
            UNIT_LINEAR: begin
                mux_rd_cmd_valid      = lin_rd_cmd_valid;
                mux_rd_cmd_addr       = lin_rd_cmd_addr;
                mux_rd_cmd_row_beats  = lin_rd_cmd_row_beats;
                mux_rd_cmd_row_stride = lin_rd_cmd_row_stride;
                mux_rd_cmd_num_rows   = lin_rd_cmd_num_rows;
                rd_out_ready          = lin_rd_out_ready;

                mux_wr_cmd_valid       = lin_wr_cmd_valid;
                mux_wr_cmd_addr        = lin_wr_cmd_addr;
                mux_wr_cmd_total_beats = lin_wr_cmd_total_beats;
                wr_in_valid            = lin_wr_in_valid;
                wr_in_data             = lin_wr_in_data;
                wr_in_strb             = lin_wr_in_strb;
            end
            UNIT_VEC: begin
                mux_rd_cmd_valid      = vec_rd_cmd_valid;
                mux_rd_cmd_addr       = vec_rd_cmd_addr;
                mux_rd_cmd_row_beats  = vec_rd_cmd_row_beats;
                mux_rd_cmd_row_stride = vec_rd_cmd_row_stride;
                mux_rd_cmd_num_rows   = vec_rd_cmd_num_rows;
                rd_out_ready          = vec_rd_out_ready;
            end
            UNIT_ATTN: begin
                mux_rd_cmd_valid      = attn_rd_cmd_valid;
                mux_rd_cmd_addr       = attn_rd_cmd_addr;
                mux_rd_cmd_row_beats  = attn_rd_cmd_row_beats;
                mux_rd_cmd_row_stride = attn_rd_cmd_row_stride;
                mux_rd_cmd_num_rows   = attn_rd_cmd_num_rows;
                rd_out_ready          = attn_rd_out_ready;

                mux_wr_cmd_valid       = attn_wr_cmd_valid;
                mux_wr_cmd_addr        = attn_wr_cmd_addr;
                mux_wr_cmd_total_beats = attn_wr_cmd_total_beats;
                wr_in_valid            = attn_wr_in_valid;
                wr_in_data             = attn_wr_in_data;
                wr_in_strb             = attn_wr_in_strb;
            end
            default: begin
                mux_rd_cmd_valid = 1'b0;
                mux_wr_cmd_valid = 1'b0;
            end
        endcase
    end

    // 1-cycle registered command slice on muxed rd_cmd_* -> axi_rd_dma (H6)
    reg        rd_sl_valid_r;
    reg [31:0] rd_sl_addr_r;
    reg [23:0] rd_sl_row_beats_r;
    reg [31:0] rd_sl_row_stride_r;
    reg [15:0] rd_sl_num_rows_r;

    assign rd_cmd_ready_out  = !rd_sl_valid_r;
    assign rd_busy_out       = rd_busy_in || rd_sl_valid_r;
    assign rd_cmd_valid      = rd_sl_valid_r;
    assign rd_cmd_addr       = rd_sl_addr_r;
    assign rd_cmd_row_beats  = rd_sl_row_beats_r;
    assign rd_cmd_row_stride = rd_sl_row_stride_r;
    assign rd_cmd_num_rows   = rd_sl_num_rows_r;

    always @(posedge clk) begin
        if (!rst_n) begin
            rd_sl_valid_r      <= 1'b0;
            rd_sl_addr_r       <= 32'd0;
            rd_sl_row_beats_r  <= 24'd0;
            rd_sl_row_stride_r <= 32'd0;
            rd_sl_num_rows_r   <= 16'd0;
        end else if (rd_sl_valid_r) begin
            if (rd_cmd_ready_in) begin
                rd_sl_valid_r <= 1'b0;
            end
        end else if (mux_rd_cmd_valid) begin
            rd_sl_valid_r      <= 1'b1;
            rd_sl_addr_r       <= mux_rd_cmd_addr;
            rd_sl_row_beats_r  <= mux_rd_cmd_row_beats;
            rd_sl_row_stride_r <= mux_rd_cmd_row_stride;
            rd_sl_num_rows_r   <= mux_rd_cmd_num_rows;
        end
    end

    // 1-cycle registered command slice on muxed wr_cmd_* -> axi_wr_dma
    // breaks u_dispatcher/active_unit_r -> u_wr_dma/{state,cur_addr,rem_beats}/CE
    reg        wr_sl_valid_r;
    reg [31:0] wr_sl_addr_r;
    reg [23:0] wr_sl_total_beats_r;

    assign wr_cmd_ready_out   = !wr_sl_valid_r;
    assign wr_busy_out        = wr_busy_in || wr_sl_valid_r;
    assign wr_cmd_valid       = wr_sl_valid_r;
    assign wr_cmd_addr        = wr_sl_addr_r;
    assign wr_cmd_total_beats = wr_sl_total_beats_r;

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_sl_valid_r       <= 1'b0;
            wr_sl_addr_r        <= 32'd0;
            wr_sl_total_beats_r <= 24'd0;
        end else if (wr_sl_valid_r) begin
            if (wr_cmd_ready_in) begin
                wr_sl_valid_r <= 1'b0;
            end
        end else if (mux_wr_cmd_valid) begin
            wr_sl_valid_r       <= 1'b1;
            wr_sl_addr_r        <= mux_wr_cmd_addr;
            wr_sl_total_beats_r <= mux_wr_cmd_total_beats;
        end
    end

endmodule
