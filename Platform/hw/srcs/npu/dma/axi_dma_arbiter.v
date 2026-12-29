`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Muxes axi_rd_dma and axi_wr_dma ports across active NPU unit
// (sys_unit, linear_unit, vec_unit [read-only], attn_unit). Only one unit is active at a time.
//////////////////////////////////////////////////////////////////////////////////

module axi_dma_arbiter (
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

    // To axi_rd_dma
    output reg          rd_cmd_valid,
    output reg  [31:0]  rd_cmd_addr,
    output reg  [23:0]  rd_cmd_row_beats,
    output reg  [31:0]  rd_cmd_row_stride,
    output reg  [15:0]  rd_cmd_num_rows,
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

    // To axi_wr_dma
    output reg          wr_cmd_valid,
    output reg  [31:0]  wr_cmd_addr,
    output reg  [23:0]  wr_cmd_total_beats,
    output reg          wr_in_valid,
    output reg  [127:0] wr_in_data,
    output reg  [15:0]  wr_in_strb
);

    localparam [2:0] UNIT_LINEAR = 3'd4;
    localparam [2:0] UNIT_VEC    = 3'd5;
    localparam [2:0] UNIT_ATTN   = 3'd6;
    localparam [2:0] UNIT_SYS    = 3'd7;

    always @(*) begin
        rd_cmd_valid       = 1'b0;
        rd_cmd_addr        = 32'd0;
        rd_cmd_row_beats   = 24'd0;
        rd_cmd_row_stride  = 32'd0;
        rd_cmd_num_rows    = 16'd0;
        rd_out_ready       = 1'b0;

        wr_cmd_valid       = 1'b0;
        wr_cmd_addr        = 32'd0;
        wr_cmd_total_beats = 24'd0;
        wr_in_valid        = 1'b0;
        wr_in_data         = 128'd0;
        wr_in_strb         = 16'd0;

        case (active_unit)
            UNIT_SYS: begin
                rd_cmd_valid       = sys_rd_cmd_valid;
                rd_cmd_addr        = sys_rd_cmd_addr;
                rd_cmd_row_beats   = sys_rd_cmd_row_beats;
                rd_cmd_row_stride  = sys_rd_cmd_row_stride;
                rd_cmd_num_rows    = sys_rd_cmd_num_rows;
                rd_out_ready       = sys_rd_out_ready;

                wr_cmd_valid       = sys_wr_cmd_valid;
                wr_cmd_addr        = sys_wr_cmd_addr;
                wr_cmd_total_beats = sys_wr_cmd_total_beats;
                wr_in_valid        = sys_wr_in_valid;
                wr_in_data         = sys_wr_in_data;
                wr_in_strb         = sys_wr_in_strb;
            end
            UNIT_LINEAR: begin
                rd_cmd_valid       = lin_rd_cmd_valid;
                rd_cmd_addr        = lin_rd_cmd_addr;
                rd_cmd_row_beats   = lin_rd_cmd_row_beats;
                rd_cmd_row_stride  = lin_rd_cmd_row_stride;
                rd_cmd_num_rows    = lin_rd_cmd_num_rows;
                rd_out_ready       = lin_rd_out_ready;

                wr_cmd_valid       = lin_wr_cmd_valid;
                wr_cmd_addr        = lin_wr_cmd_addr;
                wr_cmd_total_beats = lin_wr_cmd_total_beats;
                wr_in_valid        = lin_wr_in_valid;
                wr_in_data         = lin_wr_in_data;
                wr_in_strb         = lin_wr_in_strb;
            end
            UNIT_VEC: begin
                rd_cmd_valid       = vec_rd_cmd_valid;
                rd_cmd_addr        = vec_rd_cmd_addr;
                rd_cmd_row_beats   = vec_rd_cmd_row_beats;
                rd_cmd_row_stride  = vec_rd_cmd_row_stride;
                rd_cmd_num_rows    = vec_rd_cmd_num_rows;
                rd_out_ready       = vec_rd_out_ready;
            end
            UNIT_ATTN: begin
                rd_cmd_valid       = attn_rd_cmd_valid;
                rd_cmd_addr        = attn_rd_cmd_addr;
                rd_cmd_row_beats   = attn_rd_cmd_row_beats;
                rd_cmd_row_stride  = attn_rd_cmd_row_stride;
                rd_cmd_num_rows    = attn_rd_cmd_num_rows;
                rd_out_ready       = attn_rd_out_ready;

                wr_cmd_valid       = attn_wr_cmd_valid;
                wr_cmd_addr        = attn_wr_cmd_addr;
                wr_cmd_total_beats = attn_wr_cmd_total_beats;
                wr_in_valid        = attn_wr_in_valid;
                wr_in_data         = attn_wr_in_data;
                wr_in_strb         = attn_wr_in_strb;
            end
            default: begin
                rd_cmd_valid = 1'b0;
                wr_cmd_valid = 1'b0;
            end
        endcase
    end

endmodule
