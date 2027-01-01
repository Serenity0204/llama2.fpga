`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Thin structural wrapper for the FlashAttention Engine (funct3 = 6, read-only DMA).
// Connects attn_ctrl + attn_flash_dp (5 composable tile micro-ops: op = 0..4).
//////////////////////////////////////////////////////////////////////////////////

module attn_unit #(
    parameter integer ACT_AW = 13
) (
    input  wire              clk,
    input  wire              rst_n,

    // Dispatch interface
    input  wire              start_i,
    input  wire [5:0]        op_i,
    input  wire [31:0]       rs1_i,
    input  wire [31:0]       rs2_i,
    input  wire [63:0]       arg0_i,
    input  wire [63:0]       arg1_i,
    input  wire [63:0]       arg2_i,
    output wire              done_o,
    output wire [31:0]       result_o,

    // Read DMA interface (read-only)
    output wire              rd_cmd_valid_o,
    input  wire              rd_cmd_ready_i,
    output wire [31:0]       rd_cmd_addr_o,
    output wire [23:0]       rd_cmd_row_beats_o,
    output wire [31:0]       rd_cmd_row_stride_o,
    output wire [15:0]       rd_cmd_num_rows_o,
    input  wire              rd_out_valid_i,
    input  wire [127:0]      rd_out_data_i,
    output wire              rd_out_ready_o,
    input  wire              rd_busy_i,
    input  wire              rd_err_i,

    // Activation SRAM interface
    output wire              sram_wr_en_o,
    output wire [ACT_AW-1:0] sram_wr_addr_o,
    output wire [127:0]      sram_wr_data_o,
    output wire [15:0]       sram_wr_strb_o,
    output wire              sram_rd_en_o,
    output wire [ACT_AW-1:0] sram_rd_addr_o,
    input  wire [127:0]      sram_rd_data_i
);

    wire [2:0]         cfg_op;
    wire [31:0]        cfg_exp_ddr;
    wire [16:0]        cfg_q_act;
    wire [4:0]         cfg_kv_mul;
    wire [4:0]         cfg_num_heads;
    wire [4:0]         cfg_num_kv_heads;
    wire [4:0]         cfg_chunks_per_head;
    wire [6:0]         cfg_kv_row_beats;
    wire [6:0]         cfg_dim_beats;
    wire [8:0]         cfg_dim_words;
    wire [7:0]         cfg_q_stride_chunks;
    wire               cfg_is_mq;
    wire [2:0]         cfg_nq_m1;

    wire [31:0]        cfg_keys_ddr;
    wire [31:0]        cfg_values_ddr;
    wire [16:0]        cfg_out_act;
    wire [6:0]         cfg_tile_len;
    wire               cfg_causal_tail;
    wire signed [15:0] cfg_causal_offset;
    wire               cfg_update_max;
    wire               cfg_reset_max;
    wire               cfg_do_rescale;
    wire signed [31:0] cfg_score_rq_m;
    wire [5:0]         cfg_score_rq_s;
    wire signed [31:0] cfg_attend_rq_m;
    wire [5:0]         cfg_attend_rq_s;

    wire flash_start, flash_done, flash_err;

    wire              fl_sram_wr_en;
    wire [ACT_AW-1:0] fl_sram_wr_addr;
    wire [127:0]      fl_sram_wr_data;
    wire [15:0]       fl_sram_wr_strb;

    // Register act_sram write port to break datapath -> act_sram_arbiter -> BRAM DIADI path.
    reg              sram_wr_en_q;
    reg [ACT_AW-1:0] sram_wr_addr_q;
    reg [127:0]      sram_wr_data_q;
    reg [15:0]       sram_wr_strb_q;

    always @(posedge clk) begin
        if (!rst_n) begin
            sram_wr_en_q   <= 1'b0;
            sram_wr_addr_q <= {ACT_AW{1'b0}};
            sram_wr_data_q <= 128'd0;
            sram_wr_strb_q <= 16'd0;
        end else begin
            sram_wr_en_q   <= fl_sram_wr_en;
            sram_wr_addr_q <= fl_sram_wr_addr;
            sram_wr_data_q <= fl_sram_wr_data;
            sram_wr_strb_q <= fl_sram_wr_strb;
        end
    end

    assign sram_wr_en_o   = sram_wr_en_q;
    assign sram_wr_addr_o = sram_wr_addr_q;
    assign sram_wr_data_o = sram_wr_data_q;
    assign sram_wr_strb_o = sram_wr_strb_q;

    attn_ctrl #(
        .ACT_AW(ACT_AW)
    ) u_ctrl (
        .clk                  (clk),
        .rst_n                (rst_n),
        .start_i              (start_i),
        .op_i                 (op_i),
        .rs1_i                (rs1_i),
        .rs2_i                (rs2_i),
        .arg0_i               (arg0_i),
        .arg1_i               (arg1_i),
        .arg2_i               (arg2_i),
        .done_o               (done_o),
        .result_o             (result_o),
        .cfg_op_o             (cfg_op),
        .cfg_exp_ddr_o        (cfg_exp_ddr),
        .cfg_q_act_o          (cfg_q_act),
        .cfg_kv_mul_o         (cfg_kv_mul),
        .cfg_num_heads_o      (cfg_num_heads),
        .cfg_num_kv_heads_o   (cfg_num_kv_heads),
        .cfg_chunks_per_head_o(cfg_chunks_per_head),
        .cfg_kv_row_beats_o   (cfg_kv_row_beats),
        .cfg_dim_beats_o      (cfg_dim_beats),
        .cfg_dim_words_o      (cfg_dim_words),
        .cfg_q_stride_chunks_o(cfg_q_stride_chunks),
        .cfg_is_mq_o          (cfg_is_mq),
        .cfg_nq_m1_o          (cfg_nq_m1),
        .cfg_keys_ddr_o       (cfg_keys_ddr),
        .cfg_values_ddr_o     (cfg_values_ddr),
        .cfg_out_act_o        (cfg_out_act),
        .cfg_tile_len_o       (cfg_tile_len),
        .cfg_causal_tail_o    (cfg_causal_tail),
        .cfg_causal_offset_o  (cfg_causal_offset),
        .cfg_update_max_o     (cfg_update_max),
        .cfg_reset_max_o      (cfg_reset_max),
        .cfg_do_rescale_o     (cfg_do_rescale),
        .cfg_score_rq_m_o     (cfg_score_rq_m),
        .cfg_score_rq_s_o     (cfg_score_rq_s),
        .cfg_attend_rq_m_o    (cfg_attend_rq_m),
        .cfg_attend_rq_s_o    (cfg_attend_rq_s),
        .flash_start_o        (flash_start),
        .flash_done_i         (flash_done),
        .flash_err_i          (flash_err)
    );

    attn_flash_dp #(
        .ACT_AW(ACT_AW)
    ) u_flash (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (flash_start),
        .op_i               (cfg_op),
        .exp_lut_ddr_i      (cfg_exp_ddr),
        .q_act_i            (cfg_q_act),
        .kv_mul_i           (cfg_kv_mul),
        .num_heads_i        (cfg_num_heads),
        .num_kv_heads_i     (cfg_num_kv_heads),
        .chunks_per_head_i  (cfg_chunks_per_head),
        .kv_row_beats_i     (cfg_kv_row_beats),
        .dim_beats_i        (cfg_dim_beats),
        .dim_words_i        (cfg_dim_words),
        .q_stride_chunks_i  (cfg_q_stride_chunks),
        .is_mq_i            (cfg_is_mq),
        .nq_m1_i            (cfg_nq_m1),
        .keys_ddr_i         (cfg_keys_ddr),
        .values_ddr_i       (cfg_values_ddr),
        .out_act_i          (cfg_out_act),
        .tile_len_i         (cfg_tile_len),
        .causal_tail_i      (cfg_causal_tail),
        .causal_offset_i    (cfg_causal_offset),
        .update_max_i       (cfg_update_max),
        .reset_max_i        (cfg_reset_max),
        .do_rescale_i       (cfg_do_rescale),
        .score_rq_m_i       (cfg_score_rq_m),
        .score_rq_s_i       (cfg_score_rq_s),
        .attend_rq_m_i      (cfg_attend_rq_m),
        .attend_rq_s_i      (cfg_attend_rq_s),
        .done_o             (flash_done),
        .err_o              (flash_err),
        .sram_wr_en_o       (fl_sram_wr_en),
        .sram_wr_addr_o     (fl_sram_wr_addr),
        .sram_wr_data_o     (fl_sram_wr_data),
        .sram_wr_strb_o     (fl_sram_wr_strb),
        .sram_rd_en_o       (sram_rd_en_o),
        .sram_rd_addr_o     (sram_rd_addr_o),
        .sram_rd_data_i     (sram_rd_data_i),
        .rd_cmd_valid_o     (rd_cmd_valid_o),
        .rd_cmd_ready_i     (rd_cmd_ready_i),
        .rd_cmd_addr_o      (rd_cmd_addr_o),
        .rd_cmd_row_beats_o (rd_cmd_row_beats_o),
        .rd_cmd_row_stride_o(rd_cmd_row_stride_o),
        .rd_cmd_num_rows_o  (rd_cmd_num_rows_o),
        .rd_out_valid_i     (rd_out_valid_i),
        .rd_out_data_i      (rd_out_data_i),
        .rd_out_ready_o     (rd_out_ready_o),
        .rd_busy_i          (rd_busy_i),
        .rd_err_i           (rd_err_i)
    );

endmodule
