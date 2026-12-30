`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Elementwise / LUT Vector Processing Unit (funct3 = 5, NPU v8).
//
// Thin structural wrapper connecting:
//   - vec_ctrl     : 3-stage registered command validation, batched nvec=1..8 loop
//   - vec_math     : exact sequential isqrt64 + div64_32
//   - vec_dp       : streaming act_sram + axi_rd_dma datapath with LUT cache + VEC_EMBED
//   - requant_pipe : shared 5-cycle bit-exact fixed-point requantizer
//////////////////////////////////////////////////////////////////////////////////

module vec_unit #(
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
    output wire [31:0]       vec_shifts_o,
    output wire [7:0]        vec_shift_dirs_o,
    output wire              done_o,
    output wire [31:0]       result_o,

    // Read DMA interface (weights/tables/delta; VPU never needs write DMA)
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

    // Controller <-> datapath config
    wire               dp_start, dp_done, dp_err;
    wire [29:0]        dp_val;
    wire [2:0]         cfg_op;
    wire [16:0]        cfg_act0, cfg_act1, cfg_act2, cfg_tmp_act;
    wire [12:0]        cfg_size;
    wire [7:0]         cfg_head_size;
    wire               cfg_flag;
    wire [31:0]        cfg_ddr_addr;
    wire signed [31:0] cfg_eps_or_shift;
    wire signed [31:0] cfg_rq_m;
    wire [31:0]        cfg_rq_s;

    // Shared divider mux (ctrl uses it only during ST_CHECK_MOD for VEC_ROPE;
    // dp uses it only during ST_RUN for VEC_RMSNORM — mutually exclusive!)
    wire        chk_div_start;
    wire [63:0] chk_div_num;
    wire [31:0] chk_div_den;
    wire        dp_div_start;
    wire [63:0] dp_div_num;
    wire [31:0] dp_div_den;
    wire        div_done;
    wire [63:0] div_q;
    wire [31:0] div_r;

    wire        div_start = chk_div_start | dp_div_start;
    wire [63:0] div_num   = chk_div_start ? chk_div_num : dp_div_num;
    wire [31:0] div_den   = chk_div_start ? chk_div_den : dp_div_den;

    // Shared isqrt64
    wire        sqrt_start, sqrt_done;
    wire [63:0] sqrt_x;
    wire [31:0] sqrt_res;

    // Shared requant_pipe
    wire               rq_in_valid, rq_out_valid;
    wire signed [31:0] rq_in_x, rq_in_m, rq_out_x;
    wire [31:0]        rq_in_s;
    wire [4:0]         rq_in_meta, rq_out_meta;

    vec_ctrl #(
        .ACT_AW(ACT_AW)
    ) u_ctrl (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (start_i),
        .op_i               (op_i),
        .rs1_i              (rs1_i),
        .rs2_i              (rs2_i),
        .arg0_i             (arg0_i),
        .arg1_i             (arg1_i),
        .arg2_i             (arg2_i),
        .vec_shifts_o       (vec_shifts_o),
        .vec_shift_dirs_o   (vec_shift_dirs_o),
        .done_o             (done_o),
        .result_o           (result_o),
        .chk_div_start_o    (chk_div_start),
        .chk_div_num_o      (chk_div_num),
        .chk_div_den_o      (chk_div_den),
        .chk_div_done_i     (div_done),
        .chk_div_rem_i      (div_r),
        .dp_start_o         (dp_start),
        .cfg_op_o           (cfg_op),
        .cfg_act0_o         (cfg_act0),
        .cfg_act1_o         (cfg_act1),
        .cfg_act2_o         (cfg_act2),
        .cfg_tmp_act_o      (cfg_tmp_act),
        .cfg_size_o         (cfg_size),
        .cfg_head_size_o    (cfg_head_size),
        .cfg_flag_o         (cfg_flag),
        .cfg_ddr_addr_o     (cfg_ddr_addr),
        .cfg_eps_or_shift_o (cfg_eps_or_shift),
        .cfg_rq_m_o         (cfg_rq_m),
        .cfg_rq_s_o         (cfg_rq_s),
        .dp_done_i          (dp_done),
        .dp_err_i           (dp_err),
        .dp_val_i           (dp_val)
    );

    vec_math u_math (
        .clk         (clk),
        .rst_n       (rst_n),
        .sqrt_start_i(sqrt_start),
        .sqrt_x_i    (sqrt_x),
        .sqrt_done_o (sqrt_done),
        .sqrt_res_o  (sqrt_res),
        .div_start_i (div_start),
        .div_num_i   (div_num),
        .div_den_i   (div_den),
        .div_done_o  (div_done),
        .div_q_o     (div_q),
        .div_r_o     (div_r)
    );

    requant_pipe #(
        .META_W(5)
    ) u_requant (
        .clk    (clk),
        .rst_n  (rst_n),
        .valid_i(rq_in_valid),
        .x_i    (rq_in_x),
        .m_i    (rq_in_m),
        .s_i    (rq_in_s),
        .meta_i (rq_in_meta),
        .valid_o(rq_out_valid),
        .out_o  (rq_out_x),
        .meta_o (rq_out_meta)
    );

    vec_dp #(
        .ACT_AW(ACT_AW)
    ) u_dp (
        .clk                (clk),
        .rst_n              (rst_n),
        .start_i            (dp_start),
        .cfg_op_i           (cfg_op),
        .cfg_act0_i         (cfg_act0),
        .cfg_act1_i         (cfg_act1),
        .cfg_act2_i         (cfg_act2),
        .cfg_tmp_act_i      (cfg_tmp_act),
        .cfg_size_i         (cfg_size),
        .cfg_head_size_i    (cfg_head_size),
        .cfg_flag_i         (cfg_flag),
        .cfg_ddr_addr_i     (cfg_ddr_addr),
        .cfg_eps_or_shift_i (cfg_eps_or_shift),
        .cfg_rq_m_i         (cfg_rq_m),
        .cfg_rq_s_i         (cfg_rq_s),
        .done_o             (dp_done),
        .err_o              (dp_err),
        .val_o              (dp_val),
        .sqrt_start_o       (sqrt_start),
        .sqrt_x_o           (sqrt_x),
        .sqrt_done_i        (sqrt_done),
        .sqrt_res_i         (sqrt_res),
        .div_start_o        (dp_div_start),
        .div_num_o          (dp_div_num),
        .div_den_o          (dp_div_den),
        .div_done_i         (div_done),
        .div_q_i            (div_q),
        .rq_valid_o         (rq_in_valid),
        .rq_x_o             (rq_in_x),
        .rq_m_o             (rq_in_m),
        .rq_s_o             (rq_in_s),
        .rq_meta_o          (rq_in_meta),
        .rq_valid_i         (rq_out_valid),
        .rq_out_i           (rq_out_x),
        .rq_meta_i          (rq_out_meta),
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
        .sram_wr_en_o       (sram_wr_en_o),
        .sram_wr_addr_o     (sram_wr_addr_o),
        .sram_wr_data_o     (sram_wr_data_o),
        .sram_wr_strb_o     (sram_wr_strb_o),
        .sram_rd_en_o       (sram_rd_en_o),
        .sram_rd_addr_o     (sram_rd_addr_o),
        .sram_rd_data_i     (sram_rd_data_i)
    );

endmodule
