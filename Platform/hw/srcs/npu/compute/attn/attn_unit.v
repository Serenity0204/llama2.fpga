`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Thin structural wrapper for the Block Attention Kernel Engine (funct3 = 6).
// Connects attn_ctrl + attn_score_dp + attn_value_dp and muxes DMA/SRAM ports.
//////////////////////////////////////////////////////////////////////////////////

module attn_unit #(
    parameter integer ACT_AW = 11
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
    output wire              done_o,
    output wire [31:0]       result_o,

    // Read DMA interface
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

    // Write DMA interface (ATTN_SCORES only)
    output wire              wr_cmd_valid_o,
    input  wire              wr_cmd_ready_i,
    output wire [31:0]       wr_cmd_addr_o,
    output wire [23:0]       wr_cmd_total_beats_o,
    output wire              wr_in_valid_o,
    input  wire              wr_in_ready_i,
    output wire [127:0]      wr_in_data_o,
    output wire [15:0]       wr_in_strb_o,
    input  wire              wr_busy_i,
    input  wire              wr_err_i,

    // Activation SRAM interface
    output wire              sram_wr_en_o,
    output wire [ACT_AW-1:0] sram_wr_addr_o,
    output wire [127:0]      sram_wr_data_o,
    output wire [15:0]       sram_wr_strb_o,
    output wire              sram_rd_en_o,
    output wire [ACT_AW-1:0] sram_rd_addr_o,
    input  wire [127:0]      sram_rd_data_i
);

    wire        op_is_values;
    wire [31:0] cfg_ddr_addr;
    wire [31:0] cfg_scores_ddr;
    wire [15:0] cfg_act_base;
    wire [15:0] cfg_acc_act;
    wire [12:0] cfg_block_len;
    wire [4:0]  cfg_kv_mul;
    wire [4:0]  cfg_num_heads;
    wire [4:0]  cfg_num_kv_heads;
    wire [4:0]  cfg_chunks_per_head;
    wire [6:0]  cfg_kv_row_beats;
    wire [6:0]  cfg_dim_beats;
    wire [8:0]  cfg_dim_words;
    wire [2:0]  cfg_score_row_beats;
    wire [7:0]  cfg_q_stride_chunks;
    wire        cfg_accumulate;

    wire        score_start, score_done, score_err;
    wire        value_start, value_done, value_err;

    // Score DP ports
    wire              sc_sram_rd_en;
    wire [ACT_AW-1:0] sc_sram_rd_addr;
    wire              sc_rd_cmd_valid;
    wire [31:0]       sc_rd_cmd_addr;
    wire [23:0]       sc_rd_cmd_row_beats;
    wire [31:0]       sc_rd_cmd_row_stride;
    wire [15:0]       sc_rd_cmd_num_rows;
    wire              sc_rd_out_ready;

    // Value DP ports
    wire              vl_sram_rd_en;
    wire [ACT_AW-1:0] vl_sram_rd_addr;
    wire              vl_rd_cmd_valid;
    wire [31:0]       vl_rd_cmd_addr;
    wire [23:0]       vl_rd_cmd_row_beats;
    wire [31:0]       vl_rd_cmd_row_stride;
    wire [15:0]       vl_rd_cmd_num_rows;
    wire              vl_rd_out_ready;

    // Mux read DMA & act_sram read port between score_dp and value_dp
    assign rd_cmd_valid_o      = op_is_values ? vl_rd_cmd_valid      : sc_rd_cmd_valid;
    assign rd_cmd_addr_o       = op_is_values ? vl_rd_cmd_addr       : sc_rd_cmd_addr;
    assign rd_cmd_row_beats_o  = op_is_values ? vl_rd_cmd_row_beats  : sc_rd_cmd_row_beats;
    assign rd_cmd_row_stride_o = op_is_values ? vl_rd_cmd_row_stride : sc_rd_cmd_row_stride;
    assign rd_cmd_num_rows_o   = op_is_values ? vl_rd_cmd_num_rows   : sc_rd_cmd_num_rows;
    assign rd_out_ready_o      = op_is_values ? vl_rd_out_ready      : sc_rd_out_ready;

    assign sram_rd_en_o        = op_is_values ? vl_sram_rd_en        : sc_sram_rd_en;
    assign sram_rd_addr_o      = op_is_values ? vl_sram_rd_addr      : sc_sram_rd_addr;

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
        .done_o               (done_o),
        .result_o             (result_o),
        .op_is_values_o       (op_is_values),
        .cfg_ddr_addr_o       (cfg_ddr_addr),
        .cfg_scores_ddr_o     (cfg_scores_ddr),
        .cfg_act_base_o       (cfg_act_base),
        .cfg_acc_act_o        (cfg_acc_act),
        .cfg_block_len_o      (cfg_block_len),
        .cfg_kv_mul_o         (cfg_kv_mul),
        .cfg_num_heads_o      (cfg_num_heads),
        .cfg_num_kv_heads_o   (cfg_num_kv_heads),
        .cfg_chunks_per_head_o(cfg_chunks_per_head),
        .cfg_kv_row_beats_o   (cfg_kv_row_beats),
        .cfg_dim_beats_o      (cfg_dim_beats),
        .cfg_dim_words_o      (cfg_dim_words),
        .cfg_score_row_beats_o(cfg_score_row_beats),
        .cfg_q_stride_chunks_o(cfg_q_stride_chunks),
        .cfg_accumulate_o     (cfg_accumulate),
        .score_start_o        (score_start),
        .score_done_i         (score_done),
        .score_err_i          (score_err),
        .value_start_o        (value_start),
        .value_done_i         (value_done),
        .value_err_i          (value_err)
    );

    attn_score_dp #(
        .ACT_AW(ACT_AW)
    ) u_score_dp (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start_i             (score_start),
        .keys_ddr_i          (cfg_ddr_addr),
        .scores_ddr_i        (cfg_scores_ddr),
        .q_act_i             (cfg_act_base),
        .block_len_i         (cfg_block_len),
        .kv_mul_i            (cfg_kv_mul),
        .num_heads_i         (cfg_num_heads),
        .num_kv_heads_i      (cfg_num_kv_heads),
        .chunks_per_head_i   (cfg_chunks_per_head),
        .kv_row_beats_i      (cfg_kv_row_beats),
        .dim_beats_i         (cfg_dim_beats),
        .score_row_beats_i   (cfg_score_row_beats),
        .q_stride_chunks_i   (cfg_q_stride_chunks),
        .done_o              (score_done),
        .err_o               (score_err),
        .sram_rd_en_o        (sc_sram_rd_en),
        .sram_rd_addr_o      (sc_sram_rd_addr),
        .sram_rd_data_i      (sram_rd_data_i),
        .rd_cmd_valid_o      (sc_rd_cmd_valid),
        .rd_cmd_ready_i      (rd_cmd_ready_i),
        .rd_cmd_addr_o       (sc_rd_cmd_addr),
        .rd_cmd_row_beats_o  (sc_rd_cmd_row_beats),
        .rd_cmd_row_stride_o (sc_rd_cmd_row_stride),
        .rd_cmd_num_rows_o   (sc_rd_cmd_num_rows),
        .rd_out_valid_i      (rd_out_valid_i),
        .rd_out_data_i       (rd_out_data_i),
        .rd_out_ready_o      (sc_rd_out_ready),
        .rd_busy_i           (rd_busy_i),
        .rd_err_i            (rd_err_i),
        .wr_cmd_valid_o      (wr_cmd_valid_o),
        .wr_cmd_ready_i      (wr_cmd_ready_i),
        .wr_cmd_addr_o       (wr_cmd_addr_o),
        .wr_cmd_total_beats_o(wr_cmd_total_beats_o),
        .wr_in_valid_o       (wr_in_valid_o),
        .wr_in_ready_i       (wr_in_ready_i),
        .wr_in_data_o        (wr_in_data_o),
        .wr_in_strb_o        (wr_in_strb_o),
        .wr_busy_i           (wr_busy_i),
        .wr_err_i            (wr_err_i)
    );

    attn_value_dp #(
        .ACT_AW(ACT_AW)
    ) u_value_dp (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (value_start),
        .values_ddr_i       (cfg_ddr_addr),
        .accumulate_i       (cfg_accumulate),
        .probs_act_i        (cfg_act_base),
        .acc_act_i          (cfg_acc_act),
        .block_len_i        (cfg_block_len),
        .kv_mul_i           (cfg_kv_mul),
        .num_kv_heads_i     (cfg_num_kv_heads),
        .chunks_per_head_i  (cfg_chunks_per_head),
        .kv_row_beats_i     (cfg_kv_row_beats),
        .dim_words_i        (cfg_dim_words),
        .score_row_beats_i  (cfg_score_row_beats),
        .q_stride_chunks_i  (cfg_q_stride_chunks),
        .done_o             (value_done),
        .err_o              (value_err),
        .sram_wr_en_o       (sram_wr_en_o),
        .sram_wr_addr_o     (sram_wr_addr_o),
        .sram_wr_data_o     (sram_wr_data_o),
        .sram_wr_strb_o     (sram_wr_strb_o),
        .sram_rd_en_o       (vl_sram_rd_en),
        .sram_rd_addr_o     (vl_sram_rd_addr),
        .sram_rd_data_i     (sram_rd_data_i),
        .rd_cmd_valid_o     (vl_rd_cmd_valid),
        .rd_cmd_ready_i     (rd_cmd_ready_i),
        .rd_cmd_addr_o      (vl_rd_cmd_addr),
        .rd_cmd_row_beats_o (vl_rd_cmd_row_beats),
        .rd_cmd_row_stride_o(vl_rd_cmd_row_stride),
        .rd_cmd_num_rows_o  (vl_rd_cmd_num_rows),
        .rd_out_valid_i     (rd_out_valid_i),
        .rd_out_data_i      (rd_out_data_i),
        .rd_out_ready_o     (vl_rd_out_ready),
        .rd_busy_i          (rd_busy_i),
        .rd_err_i           (rd_err_i)
    );

endmodule
