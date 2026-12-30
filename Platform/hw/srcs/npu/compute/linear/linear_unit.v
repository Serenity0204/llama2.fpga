`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Thin structural wrapper for the Unified Linear Engine (funct3 = 4, op = 0).
// Connects linear_ctrl + linear_datapath + linear_epilogue (NPU v8: NVEC=8, ACT_AW=13).
//////////////////////////////////////////////////////////////////////////////////

module linear_unit #(
    parameter integer NVEC   = 8,
    parameter integer ACT_AW = 13
) (
    input  wire              clk,
    input  wire              rst_n,

    // Dispatch interface
    input  wire              start_i,
    input  wire [5:0]        op_i,
    input  wire [31:0]       mode_i,
    input  wire [31:0]       res32_shifts_i,
    input  wire [63:0]       arg0_i,
    input  wire [63:0]       arg1_i,
    input  wire [63:0]       arg2_i,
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

    // Write DMA interface (Out32)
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

    localparam integer VEC_W = (NVEC > 1) ? $clog2(NVEC) : 1;

    // Config wires
    wire             cfg_is_int4;
    wire [2:0]       cfg_epi;
    wire [VEC_W-1:0] cfg_nvec_m1;
    wire [15:0]      cfg_rows;
    wire [16:0]      cfg_out_act;
    wire [15:0]      cfg_out_stride;
    wire [39:0]      cfg_res32_shifts;
    wire             cfg_start_pulse;

    // Ctrl -> Datapath
    wire               x_wr_en;
    wire [VEC_W-1:0]   x_wr_vec;
    wire [6:0]         x_wr_beat;
    wire [127:0]       x_wr_data;
    wire               scale_wr_en;
    wire [1:0]         scale_wr_idx;
    wire [127:0]       scale_wr_data;
    wire               feed_valid;
    wire [127:0]       feed_w_beat;
    wire [6:0]         feed_w_beat_idx;
    wire [15:0]        feed_row_idx;
    wire signed [31:0] feed_row_m;
    wire [31:0]        feed_row_s;
    wire [5:0]         feed_grp_idx;
    wire               feed_grp_first;
    wire               feed_grp_last;
    wire               feed_row_first;
    wire               feed_row_last;
    wire               dp_busy;

    // Datapath -> Epilogue
    wire               row_out_valid;
    wire [NVEC*32-1:0] row_out_acc;
    wire signed [31:0] row_out_m;
    wire [31:0]        row_out_s;
    wire [15:0]        row_out_idx;

    // Epilogue -> Ctrl
    wire        epi_bp;
    wire        epi_busy;
    wire [31:0] epi_argmax_r0;

    // act_sram read port mux: ST_LOAD_X drives x_sram_rd, Residual epilogue drives epi_sram_rd
    wire              x_sram_rd_en;
    wire [ACT_AW-1:0] x_sram_rd_addr;
    wire              epi_sram_rd_en;
    wire [ACT_AW-1:0] epi_sram_rd_addr;

    assign sram_rd_en_o   = x_sram_rd_en | epi_sram_rd_en;
    assign sram_rd_addr_o = x_sram_rd_en ? x_sram_rd_addr : epi_sram_rd_addr;

    linear_ctrl #(
        .NVEC  (NVEC),
        .ACT_AW(ACT_AW),
        .VEC_W (VEC_W)
    ) u_ctrl (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (start_i),
        .op_i               (op_i),
        .mode_i             (mode_i),
        .res32_shifts_i     (res32_shifts_i),
        .arg0_i             (arg0_i),
        .arg1_i             (arg1_i),
        .arg2_i             (arg2_i),
        .done_o             (done_o),
        .result_o           (result_o),
        .cfg_is_int4_o      (cfg_is_int4),
        .cfg_epi_o          (cfg_epi),
        .cfg_nvec_m1_o      (cfg_nvec_m1),
        .cfg_rows_o         (cfg_rows),
        .cfg_out_act_o      (cfg_out_act),
        .cfg_out_stride_o   (cfg_out_stride),
        .cfg_res32_shifts_o (cfg_res32_shifts),
        .cfg_start_pulse_o  (cfg_start_pulse),
        .x_sram_rd_en_o     (x_sram_rd_en),
        .x_sram_rd_addr_o   (x_sram_rd_addr),
        .x_sram_rd_data_i   (sram_rd_data_i),
        .x_wr_en_o          (x_wr_en),
        .x_wr_vec_o         (x_wr_vec),
        .x_wr_beat_o        (x_wr_beat),
        .x_wr_data_o        (x_wr_data),
        .scale_wr_en_o      (scale_wr_en),
        .scale_wr_idx_o     (scale_wr_idx),
        .scale_wr_data_o    (scale_wr_data),
        .feed_valid_o       (feed_valid),
        .feed_w_beat_o      (feed_w_beat),
        .feed_w_beat_idx_o  (feed_w_beat_idx),
        .feed_row_idx_o     (feed_row_idx),
        .feed_row_m_o       (feed_row_m),
        .feed_row_s_o       (feed_row_s),
        .feed_grp_idx_o     (feed_grp_idx),
        .feed_grp_first_o   (feed_grp_first),
        .feed_grp_last_o    (feed_grp_last),
        .feed_row_first_o   (feed_row_first),
        .feed_row_last_o    (feed_row_last),
        .dp_busy_i          (dp_busy),
        .epi_bp_i           (epi_bp),
        .epi_busy_i         (epi_busy),
        .epi_argmax_r0_i    (epi_argmax_r0),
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
        .rd_err_i           (rd_err_i),
        .wr_cmd_valid_o     (wr_cmd_valid_o),
        .wr_cmd_ready_i     (wr_cmd_ready_i),
        .wr_cmd_addr_o      (wr_cmd_addr_o),
        .wr_cmd_total_beats_o(wr_cmd_total_beats_o),
        .wr_busy_i          (wr_busy_i),
        .wr_err_i           (wr_err_i)
    );

    linear_datapath #(
        .NVEC (NVEC),
        .VEC_W(VEC_W)
    ) u_dp (
        .clk             (clk),
        .rst_n           (rst_n),
        .cfg_is_int4_i   (cfg_is_int4),
        .cfg_nvec_m1_i   (cfg_nvec_m1),
        .x_wr_en_i       (x_wr_en),
        .x_wr_vec_i      (x_wr_vec),
        .x_wr_beat_i     (x_wr_beat),
        .x_wr_data_i     (x_wr_data),
        .scale_wr_en_i   (scale_wr_en),
        .scale_wr_idx_i  (scale_wr_idx),
        .scale_wr_data_i (scale_wr_data),
        .feed_valid_i    (feed_valid),
        .feed_w_beat_i   (feed_w_beat),
        .feed_w_beat_idx_i(feed_w_beat_idx),
        .feed_row_idx_i  (feed_row_idx),
        .feed_row_m_i    (feed_row_m),
        .feed_row_s_i    (feed_row_s),
        .feed_grp_idx_i  (feed_grp_idx),
        .feed_grp_first_i(feed_grp_first),
        .feed_grp_last_i (feed_grp_last),
        .feed_row_first_i(feed_row_first),
        .feed_row_last_i (feed_row_last),
        .row_out_valid_o (row_out_valid),
        .row_out_acc_o   (row_out_acc),
        .row_out_m_o     (row_out_m),
        .row_out_s_o     (row_out_s),
        .row_out_idx_o   (row_out_idx),
        .busy_o          (dp_busy)
    );

    linear_epilogue #(
        .NVEC  (NVEC),
        .ACT_AW(ACT_AW),
        .VEC_W (VEC_W)
    ) u_epi (
        .clk              (clk),
        .rst_n            (rst_n),
        .cfg_start_pulse_i(cfg_start_pulse),
        .cfg_epi_i        (cfg_epi),
        .cfg_nvec_m1_i    (cfg_nvec_m1),
        .cfg_rows_i       (cfg_rows),
        .cfg_out_act_i    (cfg_out_act),
        .cfg_out_stride_i (cfg_out_stride),
        .cfg_res32_shifts_i(cfg_res32_shifts),
        .row_valid_i      (row_out_valid),
        .row_acc_i        (row_out_acc),
        .row_m_i          (row_out_m),
        .row_s_i          (row_out_s),
        .row_idx_i        (row_out_idx),
        .bp_o             (epi_bp),
        .busy_o           (epi_busy),
        .argmax_r0_o      (epi_argmax_r0),
        .sram_wr_en_o     (sram_wr_en_o),
        .sram_wr_addr_o   (sram_wr_addr_o),
        .sram_wr_data_o   (sram_wr_data_o),
        .sram_wr_strb_o   (sram_wr_strb_o),
        .sram_rd_en_o     (epi_sram_rd_en),
        .sram_rd_addr_o   (epi_sram_rd_addr),
        .sram_rd_data_i   (sram_rd_data_i),
        .wr_in_valid_o    (wr_in_valid_o),
        .wr_in_ready_i    (wr_in_ready_i),
        .wr_in_data_o     (wr_in_data_o),
        .wr_in_strb_o     (wr_in_strb_o)
    );

endmodule
