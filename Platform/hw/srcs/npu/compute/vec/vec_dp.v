`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Pipelined Streaming Elementwise / LUT Vector Datapath (vec_dp, NPU v7).
//
// All 6 VPU ops are 100% bit-exact with CPUVectorOps.cpp and
// Transformer.cpp::addShiftedResidual:
//   0: VEC_RMSNORM      (int16 v4 / int32 v5 HDR -> int8)
//   1: VEC_ROPE         (int16 -> int8, local 128x16b cos_sin_buf)
//   2: VEC_SWIGLU8      (int8 x int8 w/ cached 256x16b LUT -> int8)
//   3: VEC_SWIGLU16_DYN (int16 x int16 w/ cached 257x16b LUT PWL -> int8 + hpShiftK)
//   4: VEC_RES_ADD32    (in-place int32 += shifted int32 from SRAM or DDR)
//   5: VEC_REQUANT      (int32 -> int8)
//
// NPU v7 upgrades for 150 MHz+ closure & throughput:
//   - Every DSP input and LUT/BRAM read output is strictly registered.
//   - Hot inner element loops are pipelined at ~1 element/cycle (SWIGLU8,
//     SWIGLU16 Pass 1 & 2, RMSNORM MAX/SS/OUT, RES_ADD32, ROPE, REQUANT).
//   - 2-cycle CLZ/shift, 2-stage 64-bit partial-product adds, registered abs32.
//   - Tail-byte masking on sram_wr_strb handles ANY size >= 1 (e.g. 172, 65).
//////////////////////////////////////////////////////////////////////////////////

module vec_dp #(
    parameter integer ACT_AW = 13
) (
    input  wire               clk,
    input  wire               rst_n,

    // Control interface
    input  wire               start_i,
    input  wire [2:0]         cfg_op_i,
    input  wire [16:0]        cfg_act0_i,
    input  wire [16:0]        cfg_act1_i,
    input  wire [16:0]        cfg_act2_i,
    input  wire [16:0]        cfg_tmp_act_i,
    input  wire [12:0]        cfg_size_i,
    input  wire [7:0]         cfg_head_size_i,
    input  wire               cfg_flag_i,
    input  wire [31:0]        cfg_ddr_addr_i,
    input  wire signed [31:0] cfg_eps_or_shift_i,
    input  wire signed [31:0] cfg_rq_m_i,
    input  wire [31:0]        cfg_rq_s_i,
    output reg                done_o,
    output reg                err_o,
    output reg  [29:0]        val_o,

    // Shared math unit (isqrt64 / div64_32)
    output reg                sqrt_start_o,
    output reg  [63:0]        sqrt_x_o,
    input  wire               sqrt_done_i,
    input  wire [31:0]        sqrt_res_i,

    output reg                div_start_o,
    output reg  [63:0]        div_num_o,
    output reg  [31:0]        div_den_o,
    input  wire               div_done_i,
    input  wire [63:0]        div_q_i,

    // Shared requant_pipe (META_W = 5: {is_last, beat_elem_idx[3:0]})
    output reg                rq_valid_o,
    output reg  signed [31:0] rq_x_o,
    output reg  signed [31:0] rq_m_o,
    output reg  [31:0]        rq_s_o,
    output reg  [4:0]         rq_meta_o,
    input  wire               rq_valid_i,
    input  wire signed [31:0] rq_out_i,
    input  wire [4:0]         rq_meta_i,

    // Read DMA interface
    output reg                rd_cmd_valid_o,
    input  wire               rd_cmd_ready_i,
    output reg  [31:0]        rd_cmd_addr_o,
    output reg  [23:0]        rd_cmd_row_beats_o,
    output reg  [31:0]        rd_cmd_row_stride_o,
    output reg  [15:0]        rd_cmd_num_rows_o,
    input  wire               rd_out_valid_i,
    input  wire [127:0]       rd_out_data_i,
    output wire               rd_out_ready_o,
    input  wire               rd_busy_i,
    input  wire               rd_err_i,

    // Activation SRAM interface
    output reg                sram_wr_en_o,
    output reg  [ACT_AW-1:0]  sram_wr_addr_o,
    output reg  [127:0]       sram_wr_data_o,
    output reg  [15:0]        sram_wr_strb_o,
    output reg                sram_rd_en_o,
    output reg  [ACT_AW-1:0]  sram_rd_addr_o,
    input  wire [127:0]       sram_rd_data_i
);

    localparam [2:0] OP_RMSNORM     = 3'd0;
    localparam [2:0] OP_ROPE        = 3'd1;
    localparam [2:0] OP_SWIGLU8     = 3'd2;
    localparam [2:0] OP_SWIGLU16DYN = 3'd3;
    localparam [2:0] OP_RES_ADD32   = 3'd4;
    localparam [2:0] OP_REQUANT     = 3'd5;
    localparam [2:0] OP_EMBED       = 3'd6;

    // ------------------------------------------------------------------------
    // Pure bit-exact helpers matching FixedPoint.hpp
    // ------------------------------------------------------------------------
    function [7:0] sat8;
        input signed [31:0] x;
        begin
            if (x > 32'sd127)
                sat8 = 8'd127;
            else if (x < -32'sd127)
                sat8 = 8'h81; // -127 (symmetric)
            else
                sat8 = x[7:0];
        end
    endfunction

    function [15:0] sat16;
        input signed [31:0] x;
        begin
            if (x > 32'sd32767)
                sat16 = 16'd32767;
            else if (x < -32'sd32767)
                sat16 = 16'h8001; // -32767 (symmetric)
            else
                sat16 = x[15:0];
        end
    endfunction

    function [31:0] sat32;
        input signed [63:0] x;
        begin
            if (x > 64'sd2147483647)
                sat32 = 32'h7FFF_FFFF;
            else if (x < -64'sd2147483648)
                sat32 = 32'h8000_0000;
            else
                sat32 = x[31:0];
        end
    endfunction

    function [5:0] clz32;
        input [31:0] v;
        integer k;
        reg found;
        begin
            clz32 = 6'd32;
            found = 1'b0;
            for (k = 31; k >= 0; k = k - 1) begin
                if (!found && v[k]) begin
                    clz32 = 6'd31 - k[5:0];
                    found = 1'b1;
                end
            end
        end
    endfunction

    function [31:0] abs32;
        input signed [31:0] v;
        begin
            abs32 = v[31] ? (~v + 32'd1) : v;
        end
    endfunction

    // ------------------------------------------------------------------------
    // Local memories:
    //   - Cached SiLU LUT (257 x 16b in 264 slots for 33 x 8 DMA beats)
    //   - Dual-read copy keeps both y0 and y1 LUT reads registered in 1 cycle
    //   - RoPE cos_sin_buf (128 x 16b for max headSize = 128)
    // ------------------------------------------------------------------------
    reg        cache_valid_r;
    reg [31:0] cache_ddr_addr_r;
    reg        cache_is257_r;

    (* ram_style = "distributed" *) reg signed [15:0] lut_mem  [0:263];
    (* ram_style = "distributed" *) reg signed [15:0] lut_mem2 [0:263];
    (* ram_style = "distributed" *) reg signed [15:0] cs_mem   [0:127];

    // ------------------------------------------------------------------------
    // FSM states
    // ------------------------------------------------------------------------
    localparam [5:0]
        S_IDLE            = 6'd0,
        S_DMA_CMD         = 6'd1,
        S_DMA_DRAIN       = 6'd2,
        S_TBL_RECV        = 6'd3,
        S_TBL_UNPACK      = 6'd4,
        // op 0: VEC_RMSNORM
        S_NRM_MAX_RD      = 6'd5,
        S_NRM_MAX_WAIT    = 6'd6,
        S_NRM_MAX_ISS     = 6'd7,
        S_NRM_MAX_DRAIN   = 6'd8,
        S_NRM_CLZ         = 6'd9,
        S_NRM_SHIFT       = 6'd10,
        S_NRM_EPS         = 6'd11,
        S_NRM_SS_RD       = 6'd12,
        S_NRM_SS_WAIT     = 6'd13,
        S_NRM_SS_ISS      = 6'd14,
        S_NRM_SS_DRAIN    = 6'd15,
        S_NRM_WAIT_MEAN   = 6'd16,
        S_NRM_WAIT_SQRT   = 6'd17,
        S_NRM_WAIT_INV    = 6'd18,
        S_NRM_OUT_RD      = 6'd19,
        S_NRM_OUT_WAIT    = 6'd20,
        S_NRM_OUT_DMA     = 6'd21,
        S_NRM_OUT_ISS     = 6'd22,
        // op 1: VEC_ROPE
        S_ROPE_RD         = 6'd23,
        S_ROPE_WAIT       = 6'd24,
        S_ROPE_LD_C       = 6'd25,
        S_ROPE_LD_S       = 6'd26,
        S_ROPE_MUL        = 6'd27,
        S_ROPE_PUSH0      = 6'd28,
        S_ROPE_PUSH1      = 6'd29,
        // op 2: VEC_SWIGLU8
        S_SW8_RD_H1       = 6'd30,
        S_SW8_WAIT_H1     = 6'd31,
        S_SW8_RD_H3       = 6'd32,
        S_SW8_WAIT_H3     = 6'd33,
        S_SW8_ISS         = 6'd34,
        // op 3: VEC_SWIGLU16_DYN
        S_SW16_P1_RD_H1   = 6'd35,
        S_SW16_P1_WAIT_H1 = 6'd36,
        S_SW16_P1_RD_H3   = 6'd37,
        S_SW16_P1_WAIT_H3 = 6'd38,
        S_SW16_P1_ISS     = 6'd39,
        S_SW16_DRAIN_P1   = 6'd40,
        S_SW16_CLZ        = 6'd41,
        S_SW16_CALC_SH    = 6'd42,
        S_SW16_P2_RD      = 6'd43,
        S_SW16_P2_WAIT    = 6'd44,
        S_SW16_P2_ISS     = 6'd45,
        S_SW16_P2_DRAIN   = 6'd46,
        // op 4: VEC_RES_ADD32
        S_RES_RD_X        = 6'd47,
        S_RES_WAIT_X      = 6'd48,
        S_RES_RD_D        = 6'd49,
        S_RES_WAIT_D      = 6'd50,
        S_RES_DMA_D       = 6'd51,
        S_RES_ISS         = 6'd52,
        S_RES_DRAIN       = 6'd53,
        // op 5: VEC_REQUANT
        S_RQ_RD           = 6'd54,
        S_RQ_WAIT         = 6'd55,
        S_RQ_PUSH         = 6'd56,
        // Drain & finish
        S_WAIT_RQ_DRAIN   = 6'd57,
        S_FINISH          = 6'd58,
        // op 6: VEC_EMBED
        S_EMB_DMA         = 6'd59,
        S_EMB_PUSH        = 6'd60;

    reg [5:0] state;
    reg [5:0] dma_next_state;

    // Latched config copies
    reg [2:0]         op_r;
    reg [ACT_AW-1:0]  act0_base_r, act1_base_r, act2_base_r, tmp_base_r;
    reg [12:0]        size_r;
    (* max_fanout = 8 *) reg [12:0]        size_m1_r;
    reg [12:0]        size_m2_r;
    reg [7:0]         head_size_r;
    reg [6:0]         half_head_r;
    reg               flag_r;
    reg [31:0]        ddr_addr_r;
    reg signed [31:0] eps_or_shift_r;
    reg signed [31:0] rq_m_r;
    reg [31:0]        rq_s_r;

    // Loop & staging registers
    (* max_fanout = 8 *) reg [12:0]  idx_r;
    reg [12:0]  head_base_r;
    reg [6:0]   f_idx_r;
    reg [127:0] beat_a_r;
    reg [127:0] beat_b_r;
    reg [127:0] dma_beat_r;
    reg [5:0]   tbl_beats_rem;
    reg [8:0]   tbl_wr_idx;
    reg [2:0]   unpack_cnt;
    reg         tbl_is_rope;
    reg         tbl_is_lut;

    // Shared CLZ & max-abs tracking registers
    reg [31:0] max_abs_r;
    reg [5:0]  clz_r;
    reg        rq_abs_v_r;
    reg [31:0] rq_abs_r;

    // RMSNorm registers
    reg [4:0]         nrm_shift_r;
    reg [63:0]        nrm_eps_term_r;
    reg [63:0]        ss_r;
    reg [46:0]        inv_r;
    // RMSNorm MAX pipeline: s0=abs32 -> commit max_abs_r
    reg               nrm_max_v_r;
    reg [31:0]        nrm_max_abs_r;
    // RMSNorm SS pipeline: s0=shift -> s1=mul -> s2=acc
    reg               ss_v0, ss_v1;
    (* dont_touch = "true" *) reg signed [16:0] ss_xi_r;
    (* use_dsp = "yes" *) reg [33:0] ss_sq_r;
    // RMSNorm OUT pipeline: s0=sel -> s1=mul1 -> s2=add1 -> s3=add2 -> s4=rnd -> push
    reg               no_v0, no_v1, no_v2, no_v3, no_v4;
    reg [3:0]         no_i0, no_i1, no_i2, no_i3, no_i4;
    reg               no_l0, no_l1, no_l2, no_l3, no_l4;
    (* dont_touch = "true" *) reg signed [31:0] no_m0, no_m1, no_m2, no_m3, no_m4;
    reg [31:0]        no_s0, no_s1, no_s2, no_s3, no_s4;
    reg signed [16:0] no_xi_r;
    (* use_dsp = "yes" *) reg signed [32:0] no_phi_r;
    (* use_dsp = "yes" *) reg signed [33:0] no_pmid_r;
    (* use_dsp = "yes" *) reg signed [33:0] no_plo_r;
    reg signed [63:0] no_pm_r;
    reg signed [63:0] no_plo_ext_r;
    reg signed [63:0] no_prod_r;
    reg signed [31:0] no_t32_r;

    // RoPE registers
    reg signed [15:0] rope_a_r, rope_b_r, rope_c_r, rope_s_r;
    (* use_dsp = "yes" *) reg signed [31:0] rope_ac_r, rope_bs_r, rope_as_r, rope_bc_r;

    // SwiGLU8 pipeline: s0=lut_cap -> s1=dsp_areg -> s2=mul -> s3=fabric_iso -> push
    reg               sw8_v0, sw8_v0b, sw8_v1, sw8_v2;
    reg [3:0]         sw8_i0, sw8_i0b, sw8_i1, sw8_i2;
    reg               sw8_l0, sw8_l0b, sw8_l1, sw8_l2;
    reg signed [15:0] sw8_y_s0, sw8_y_r;
    reg signed [7:0]  sw8_h3_s0, sw8_h3_r;
    (* use_dsp = "yes" *) reg signed [23:0] sw8_prod_r;
    (* use_dsp = "no", dont_touch = "true" *) reg signed [23:0] sw8_prod_s2;

    // SwiGLU16 Pass 1 pipeline: s0=prep -> s1=lut0/1 -> s2=dy -> s3=imul -> s4=iadd -> s5=mul -> s6=fabric_iso -> push
    reg               sw16_v0, sw16_v1, sw16_v2, sw16_v3, sw16_v4, sw16_v5, sw16_v6;
    reg [1:0]         sw16_i0, sw16_i1, sw16_i2, sw16_i3, sw16_i4, sw16_i5, sw16_i6;
    reg               sw16_l0, sw16_l1, sw16_l2, sw16_l3, sw16_l4, sw16_l5, sw16_l6;
    reg [7:0]         sw16_idx0;
    reg [7:0]         sw16_f0, sw16_f1, sw16_f2;
    reg signed [15:0] sw16_h0, sw16_h1, sw16_h2, sw16_h3, sw16_h4;
    reg signed [15:0] sw16_y0_1, sw16_y0_2, sw16_y0_3;
    reg signed [15:0] sw16_y1_1;
    reg signed [16:0] sw16_dy_2;
    (* use_dsp = "yes" *) reg signed [25:0] sw16_imul_3;
    reg signed [17:0] sw16_silu_4;
    (* use_dsp = "yes" *) reg signed [33:0] sw16_prod_5;
    (* use_dsp = "no", dont_touch = "true" *) reg signed [31:0] sw16_prod_s6;

    // SwiGLU16 Pass 2 pipeline: s0=add_half -> s1=shift+sat8 -> wr
    reg [4:0]         sw_shift_out_r;
    reg signed [31:0] sw16_half32_r;
    reg               sp2_v0, sp2_v1, sp2_v2;
    reg [3:0]         sp2_i0, sp2_i1, sp2_i2;
    reg               sp2_l0, sp2_l1, sp2_l2;
    reg signed [31:0] sp2_raw0, sp2_sum0;
    reg signed [31:0] sp2_rnd1;
    reg [7:0]         sp2_out2;

    // Residual Add32 pipeline: s0=pre_round -> s1=shift -> s2=add64 -> s3=sat32+wr
    reg signed [63:0] res_half_r;
    reg               res_sh_pos_r;
    reg               res_sh_zero_r;
    reg               rs_v0, rs_v1, rs_v2, rs_v3;
    reg [1:0]         rs_i0, rs_i1, rs_i2, rs_i3;
    reg               rs_l0, rs_l1, rs_l2, rs_l3;
    reg signed [63:0] rs_x0, rs_x1;
    reg signed [63:0] rs_dpre0, rs_dsh1, rs_sum2;
    reg signed [31:0] rs_sat3;

    // Output writer registers
    reg              wr_mode_i32_r;
    reg              wr_mode_i16_r;
    reg [ACT_AW-1:0] wr_beat_addr_r;
    reg [127:0]      wr_beat_buf_r;
    reg [15:0]       wr_strb_buf_r;
    reg              rq_drain_seen_last_r;
    reg              rq_r_v;
    reg signed [31:0] rq_r_out;
    reg [15:0]       rq_r_s16;
    reg [7:0]        rq_r_s8;
    reg [4:0]        rq_r_meta;
    reg [1:0]        sram_rd_wait_r;
    (* keep = "true" *) reg [127:0] sram_rd_cap_r;
    reg              rd_busy_r;
    reg              err_r;
    reg [29:0]       val_r;

    // Combinational FWFT ready handshake (exact 1-to-1 beat pop with axi_rd_dma)
    assign rd_out_ready_o = (state == S_TBL_RECV) || (state == S_NRM_OUT_DMA) ||
                            (state == S_RES_DMA_D) || (state == S_EMB_DMA) || (state == S_DMA_DRAIN);

    // Element slices from beat_a_r / beat_b_r
    wire signed [7:0]  cur_a_i8  = $signed(beat_a_r[8*idx_r[3:0] +: 8]);
    wire signed [7:0]  cur_b_i8  = $signed(beat_b_r[8*idx_r[3:0] +: 8]);
    wire signed [15:0] cur_a_i16 = $signed(beat_a_r[16*idx_r[2:0] +: 16]);
    wire signed [15:0] cur_b_i16 = $signed(beat_b_r[16*idx_r[2:0] +: 16]);
    wire signed [31:0] cur_a_i32 = $signed(beat_a_r[32*idx_r[1:0] +: 32]);
    wire signed [31:0] cur_b_i32 = $signed(beat_b_r[32*idx_r[1:0] +: 32]);

    // Odd element right after even idx_r for RoPE (always in same 128-bit beat!)
    wire [2:0]         rope_b_slot = idx_r[2:0] + 3'd1;
    wire signed [15:0] cur_rope_b  = $signed(beat_a_r[16*rope_b_slot +: 16]);

    wire is_last_elem      = (idx_r == size_m1_r);
    wire is_last_rope_pair = (idx_r == size_m2_r);

    // Beat counts
    wire [12:0] size_p1      = size_r + 13'd1;
    wire [11:0] nrm_rq_beats = size_p1[12:1];
    wire [7:0]  hs_p7        = cfg_head_size_i + 8'd7;
    wire [4:0]  rope_beats   = hs_p7[7:3];

    // RMSNorm partial-product combine & shift (pure registered inputs per stage)
    wire signed [63:0] no_phi_ext  = {no_phi_r[31:0], 32'd0};
    wire signed [63:0] no_pmid_ext = {{14{no_pmid_r[33]}}, no_pmid_r, 16'd0};
    wire signed [63:0] no_plo_ext  = {{30{no_plo_r[33]}}, no_plo_r};
    wire signed [63:0] no_t64      = (no_prod_r + 64'sd2097152) >>> 22;

    wire [4:0]  nrm_sh_calc  = (max_abs_r > 32'd32767) ? (5'd17 - clz_r[4:0]) : 5'd0;
    wire [5:0]  nrm_sh_x2    = {nrm_shift_r, 1'b0};
    wire [63:0] nrm_eps_term = (nrm_sh_x2 < 6'd32) ? ({32'd0, eps_or_shift_r} >> nrm_sh_x2[4:0]) : 64'd0;

    // SwiGLU8 LUT index: int8(h1) + 128 in [0..255]
    wire signed [8:0] sw8_idx_s = {cur_a_i8[7], cur_a_i8} + 9'sd128;

    // SwiGLU16 PWL math (registered between every operation)
    wire [16:0]        sw_u17       = {cur_a_i16[15], cur_a_i16} + 17'sd32768;
    wire signed [25:0] sw_interp_n  = sw16_imul_3 + 26'sd128;
    wire signed [17:0] sw_silu_val  = $signed({{2{sw16_y0_3[15]}}, sw16_y0_3}) + $signed(sw_interp_n[25:8]);

    wire [5:0]        sw_sh_raw     = (max_abs_r > 32'd127) ? (6'd25 - clz_r) : 6'd0;
    wire [4:0]        sw_sh_clamp   = (sw_sh_raw > 6'd24) ? 5'd24 : sw_sh_raw[4:0];
    wire signed [5:0] sw_hp_k_calc  = 6'sd12 - $signed({1'b0, sw_sh_clamp});

    // SwiGLU16 Pass 2 rounding (stage 1)
    wire signed [31:0] sp2_rounded  = (sw_shift_out_r == 5'd0) ? sp2_raw0 : (sp2_sum0 >>> sw_shift_out_r);

    // Residual Add32 math (stage 0 pre-round, stage 1 shift, stage 2 add, stage 3 sat32+wr)
    wire signed [63:0] res_x64      = {{32{cur_a_i32[31]}}, cur_a_i32};
    wire signed [63:0] res_d64      = {{32{cur_b_i32[31]}}, cur_b_i32};
    wire [4:0]         res_sh_neg   = (~eps_or_shift_r[4:0]) + 5'd1;
    reg  signed [63:0] res_d_shifted;
    always @(*) begin
        if (res_sh_pos_r) begin
            res_d_shifted = rs_dpre0 >>> eps_or_shift_r[4:0];
        end else if (res_sh_zero_r) begin
            res_d_shifted = rs_dpre0;
        end else begin
            res_d_shifted = rs_dpre0 <<< res_sh_neg;
        end
    end

    // Requant pipe output staging (combinational from registered rq_r_* stage)
    reg [127:0] nxt_wr_beat;
    reg [15:0]  nxt_wr_strb;
    reg         nxt_wr_flush;
    always @(*) begin
        nxt_wr_beat  = wr_beat_buf_r;
        nxt_wr_strb  = wr_strb_buf_r;
        nxt_wr_flush = 1'b0;
        if (rq_r_v) begin
            if (wr_mode_i32_r) begin
                nxt_wr_beat[32*rq_r_meta[1:0] +: 32] = rq_r_out;
                nxt_wr_strb[4*rq_r_meta[1:0] +: 4]   = 4'hF;
                nxt_wr_flush = (rq_r_meta[1:0] == 2'd3) || rq_r_meta[4];
            end else if (wr_mode_i16_r) begin
                nxt_wr_beat[16*rq_r_meta[2:0] +: 16] = rq_r_s16;
                nxt_wr_strb[2*rq_r_meta[2:0] +: 2]   = 2'b11;
                nxt_wr_flush = (rq_r_meta[2:0] == 3'd7) || rq_r_meta[4];
            end else begin
                nxt_wr_beat[8*rq_r_meta[3:0] +: 8] = rq_r_s8;
                nxt_wr_strb[rq_r_meta[3:0]]        = 1'b1;
                nxt_wr_flush = (rq_r_meta[3:0] == 4'd15) || rq_r_meta[4];
            end
        end
    end

    // Direct write staging (for RES_ADD32 & SWIGLU16 Pass 2 pipeline outputs)
    reg [127:0] dir_wr_beat;
    reg [15:0]  dir_wr_strb;
    reg         dir_wr_flush;
    always @(*) begin
        dir_wr_beat  = wr_beat_buf_r;
        dir_wr_strb  = wr_strb_buf_r;
        dir_wr_flush = 1'b0;
        if (rs_v3) begin
            dir_wr_beat[32*rs_i3 +: 32] = rs_sat3;
            dir_wr_strb[4*rs_i3 +: 4]   = 4'hF;
            dir_wr_flush = (rs_i3 == 2'd3) || rs_l3;
        end else if (sp2_v2) begin
            dir_wr_beat[8*sp2_i2 +: 8] = sp2_out2;
            dir_wr_strb[sp2_i2]        = 1'b1;
            dir_wr_flush = (sp2_i2 == 4'd15) || sp2_l2;
        end
    end

    // Zero-extended SRAM beat offsets from 13-bit element index idx_r (0..4095)
    wire [ACT_AW-1:0] idx_beat_i32 = {{(ACT_AW-11){1'b0}}, idx_r[12:2]};
    wire [ACT_AW-1:0] idx_beat_i16 = {{(ACT_AW-10){1'b0}}, idx_r[12:3]};
    wire [ACT_AW-1:0] idx_beat_i8  = {{(ACT_AW-9){1'b0}},  idx_r[12:4]};

    // LUT cache tag compare (registered into lut_cache_hit_r in S_IDLE -> S_DISPATCH)
    wire lut_is257_req = (cfg_op_i == OP_SWIGLU16DYN);
    reg  lut_cache_hit_r;
    reg  lut_chk_pend_r;

    // ------------------------------------------------------------------------
    // Sequential FSM + streaming pipelines
    // ------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            state                <= S_IDLE;
            dma_next_state       <= S_IDLE;
            done_o               <= 1'b0;
            err_o                <= 1'b0;
            val_o                <= 30'd0;
            sqrt_start_o         <= 1'b0;
            sqrt_x_o             <= 64'd0;
            div_start_o          <= 1'b0;
            div_num_o            <= 64'd0;
            div_den_o            <= 32'd0;
            rq_valid_o           <= 1'b0;
            rq_x_o               <= 32'sd0;
            rq_m_o               <= 32'sd0;
            rq_s_o               <= 32'd0;
            rq_meta_o            <= 5'd0;
            rd_cmd_valid_o       <= 1'b0;
            rd_cmd_addr_o        <= 32'd0;
            rd_cmd_row_beats_o   <= 24'd0;
            rd_cmd_row_stride_o  <= 32'd0;
            rd_cmd_num_rows_o    <= 16'd0;
            sram_wr_en_o         <= 1'b0;
            sram_wr_addr_o       <= {ACT_AW{1'b0}};
            sram_wr_data_o       <= 128'd0;
            sram_wr_strb_o       <= 16'd0;
            sram_rd_en_o         <= 1'b0;
            sram_rd_addr_o       <= {ACT_AW{1'b0}};
            cache_valid_r        <= 1'b0;
            cache_ddr_addr_r     <= 32'd0;
            cache_is257_r        <= 1'b0;
            lut_cache_hit_r      <= 1'b0;
            lut_chk_pend_r       <= 1'b0;
            op_r                 <= 3'd0;
            act0_base_r          <= {ACT_AW{1'b0}};
            act1_base_r          <= {ACT_AW{1'b0}};
            act2_base_r          <= {ACT_AW{1'b0}};
            tmp_base_r           <= {ACT_AW{1'b0}};
            size_r               <= 13'd0;
            size_m1_r            <= 13'd0;
            size_m2_r            <= 13'd0;
            head_size_r          <= 8'd0;
            half_head_r          <= 7'd0;
            flag_r               <= 1'b0;
            ddr_addr_r           <= 32'd0;
            eps_or_shift_r       <= 32'sd0;
            rq_m_r               <= 32'sd0;
            rq_s_r               <= 32'd0;
            idx_r                <= 13'd0;
            head_base_r          <= 13'd0;
            f_idx_r              <= 7'd0;
            beat_a_r             <= 128'd0;
            beat_b_r             <= 128'd0;
            dma_beat_r           <= 128'd0;
            tbl_beats_rem        <= 6'd0;
            tbl_wr_idx           <= 9'd0;
            unpack_cnt           <= 3'd0;
            tbl_is_rope          <= 1'b0;
            tbl_is_lut           <= 1'b0;
            max_abs_r            <= 32'd0;
            clz_r                <= 6'd0;
            rq_abs_v_r           <= 1'b0;
            rq_abs_r             <= 32'd0;
            nrm_shift_r          <= 5'd0;
            nrm_eps_term_r       <= 64'd0;
            ss_r                 <= 64'd0;
            inv_r                <= 47'd0;
            nrm_max_v_r          <= 1'b0;
            nrm_max_abs_r        <= 32'd0;
            ss_v0                <= 1'b0;
            ss_v1                <= 1'b0;
            ss_xi_r              <= 17'sd0;
            ss_sq_r              <= 34'd0;
            no_v0                <= 1'b0;
            no_v1                <= 1'b0;
            no_v2                <= 1'b0;
            no_v3                <= 1'b0;
            no_v4                <= 1'b0;
            no_i0                <= 4'd0;
            no_i1                <= 4'd0;
            no_i2                <= 4'd0;
            no_i3                <= 4'd0;
            no_i4                <= 4'd0;
            no_l0                <= 1'b0;
            no_l1                <= 1'b0;
            no_l2                <= 1'b0;
            no_l3                <= 1'b0;
            no_l4                <= 1'b0;
            no_m0                <= 32'sd0;
            no_m1                <= 32'sd0;
            no_m2                <= 32'sd0;
            no_m3                <= 32'sd0;
            no_m4                <= 32'sd0;
            no_s0                <= 32'd0;
            no_s1                <= 32'd0;
            no_s2                <= 32'd0;
            no_s3                <= 32'd0;
            no_s4                <= 32'd0;
            no_xi_r              <= 17'sd0;
            no_phi_r             <= 33'sd0;
            no_pmid_r            <= 34'sd0;
            no_plo_r             <= 34'sd0;
            no_pm_r              <= 64'sd0;
            no_plo_ext_r         <= 64'sd0;
            no_prod_r            <= 64'sd0;
            no_t32_r             <= 32'sd0;
            rope_a_r             <= 16'sd0;
            rope_b_r             <= 16'sd0;
            rope_c_r             <= 16'sd0;
            rope_s_r             <= 16'sd0;
            rope_ac_r            <= 32'sd0;
            rope_bs_r            <= 32'sd0;
            rope_as_r            <= 32'sd0;
            rope_bc_r            <= 32'sd0;
            sw8_v0               <= 1'b0;
            sw8_v0b              <= 1'b0;
            sw8_v1               <= 1'b0;
            sw8_v2               <= 1'b0;
            sw8_i0               <= 4'd0;
            sw8_i0b              <= 4'd0;
            sw8_i1               <= 4'd0;
            sw8_i2               <= 4'd0;
            sw8_l0               <= 1'b0;
            sw8_l0b              <= 1'b0;
            sw8_l1               <= 1'b0;
            sw8_l2               <= 1'b0;
            sw8_y_s0             <= 16'sd0;
            sw8_y_r              <= 16'sd0;
            sw8_h3_s0            <= 8'sd0;
            sw8_h3_r             <= 8'sd0;
            sw8_prod_r           <= 24'sd0;
            sw8_prod_s2          <= 24'sd0;
            sw16_v0              <= 1'b0;
            sw16_v1              <= 1'b0;
            sw16_v2              <= 1'b0;
            sw16_v3              <= 1'b0;
            sw16_v4              <= 1'b0;
            sw16_v5              <= 1'b0;
            sw16_v6              <= 1'b0;
            sw16_i0              <= 2'd0;
            sw16_i1              <= 2'd0;
            sw16_i2              <= 2'd0;
            sw16_i3              <= 2'd0;
            sw16_i4              <= 2'd0;
            sw16_i5              <= 2'd0;
            sw16_i6              <= 2'd0;
            sw16_l0              <= 1'b0;
            sw16_l1              <= 1'b0;
            sw16_l2              <= 1'b0;
            sw16_l3              <= 1'b0;
            sw16_l4              <= 1'b0;
            sw16_l5              <= 1'b0;
            sw16_l6              <= 1'b0;
            sw16_idx0            <= 8'd0;
            sw16_f0              <= 8'd0;
            sw16_f1              <= 8'd0;
            sw16_f2              <= 8'd0;
            sw16_h0              <= 16'sd0;
            sw16_h1              <= 16'sd0;
            sw16_h2              <= 16'sd0;
            sw16_h3              <= 16'sd0;
            sw16_h4              <= 16'sd0;
            sw16_y0_1            <= 16'sd0;
            sw16_y0_2            <= 16'sd0;
            sw16_y0_3            <= 16'sd0;
            sw16_y1_1            <= 16'sd0;
            sw16_dy_2            <= 17'sd0;
            sw16_imul_3          <= 26'sd0;
            sw16_silu_4          <= 18'sd0;
            sw16_prod_5          <= 34'sd0;
            sw16_prod_s6         <= 32'sd0;
            sw_shift_out_r       <= 5'd0;
            sw16_half32_r        <= 32'sd0;
            sp2_v0               <= 1'b0;
            sp2_v1               <= 1'b0;
            sp2_v2               <= 1'b0;
            sp2_i0               <= 4'd0;
            sp2_i1               <= 4'd0;
            sp2_i2               <= 4'd0;
            sp2_l0               <= 1'b0;
            sp2_l1               <= 1'b0;
            sp2_l2               <= 1'b0;
            sp2_raw0             <= 32'sd0;
            sp2_sum0             <= 32'sd0;
            sp2_rnd1             <= 32'sd0;
            sp2_out2             <= 8'd0;
            res_half_r           <= 64'sd0;
            res_sh_pos_r         <= 1'b0;
            res_sh_zero_r        <= 1'b0;
            rs_v0                <= 1'b0;
            rs_v1                <= 1'b0;
            rs_v2                <= 1'b0;
            rs_v3                <= 1'b0;
            rs_i0                <= 2'd0;
            rs_i1                <= 2'd0;
            rs_i2                <= 2'd0;
            rs_i3                <= 2'd0;
            rs_l0                <= 1'b0;
            rs_l1                <= 1'b0;
            rs_l2                <= 1'b0;
            rs_l3                <= 1'b0;
            rs_x0                <= 64'sd0;
            rs_x1                <= 64'sd0;
            rs_dpre0             <= 64'sd0;
            rs_dsh1              <= 64'sd0;
            rs_sum2              <= 64'sd0;
            rs_sat3              <= 32'sd0;
            wr_mode_i32_r        <= 1'b0;
            wr_mode_i16_r        <= 1'b0;
            wr_beat_addr_r       <= {ACT_AW{1'b0}};
            wr_beat_buf_r        <= 128'd0;
            wr_strb_buf_r        <= 16'd0;
            rq_drain_seen_last_r <= 1'b0;
            rq_r_v               <= 1'b0;
            rq_r_out             <= 32'sd0;
            rq_r_s16             <= 16'd0;
            rq_r_s8              <= 8'd0;
            rq_r_meta            <= 5'd0;
            sram_rd_wait_r       <= 2'd0;
            sram_rd_cap_r        <= 128'd0;
            rd_busy_r            <= 1'b0;
            err_r                <= 1'b0;
            val_r                <= 30'd0;
        end else begin
            // Default 1-cycle strobes & pipeline valid shifts
            done_o       <= 1'b0;
            rd_busy_r    <= rd_busy_i;
            sqrt_start_o <= 1'b0;
            div_start_o  <= 1'b0;
            rq_valid_o   <= 1'b0;
            sram_wr_en_o  <= 1'b0;
            sram_rd_en_o  <= 1'b0;
            sram_rd_cap_r <= sram_rd_data_i;
            rq_abs_v_r   <= 1'b0;
            nrm_max_v_r  <= 1'b0;
            ss_v0        <= 1'b0;
            ss_v1        <= ss_v0;
            no_v0        <= 1'b0;
            no_v1        <= no_v0;
            no_v2        <= no_v1;
            no_v3        <= no_v2;
            no_v4        <= no_v3;
            sw8_v0       <= 1'b0;
            sw8_v0b      <= sw8_v0;
            sw8_v1       <= sw8_v0b;
            sw8_v2       <= sw8_v1;
            sw16_v0      <= 1'b0;
            sw16_v1      <= sw16_v0;
            sw16_v2      <= sw16_v1;
            sw16_v3      <= sw16_v2;
            sw16_v4      <= sw16_v3;
            sw16_v5      <= sw16_v4;
            sw16_v6      <= sw16_v5;
            sp2_v0       <= 1'b0;
            sp2_v1       <= sp2_v0;
            sp2_v2       <= sp2_v1;
            rs_v0        <= 1'b0;
            rs_v1        <= rs_v0;
            rs_v2        <= rs_v1;
            rs_v3        <= rs_v2;

            // Sticky AXI read error tracking
            if (rd_err_i && (state != S_IDLE) && (state != S_FINISH)) begin
                err_r <= 1'b1;
                if (tbl_is_lut) begin
                    cache_valid_r <= 1'b0;
                end
            end

            // ----------------------------------------------------------------
            // Concurrent free-running inner pipelines (1 elem/cyc)
            // ----------------------------------------------------------------
            // RMSNorm MAX commit
            if (nrm_max_v_r && (nrm_max_abs_r > max_abs_r)) begin
                max_abs_r <= nrm_max_abs_r;
            end

            // RMSNorm SS: s0 -> s1 (square) -> s2 (acc)
            if (ss_v0) begin
                ss_sq_r <= $signed(ss_xi_r) * $signed(ss_xi_r);
            end
            if (ss_v1) begin
                ss_r <= ss_r + {30'd0, ss_sq_r};
            end

            // RMSNorm OUT: s0 -> s1 (3xDSP) -> s2 (hi+mid) -> s3 (+lo) -> s4 (rnd>>22) -> rq
            no_i1 <= no_i0; no_l1 <= no_l0; no_m1 <= no_m0; no_s1 <= no_s0;
            no_i2 <= no_i1; no_l2 <= no_l1; no_m2 <= no_m1; no_s2 <= no_s1;
            no_i3 <= no_i2; no_l3 <= no_l2; no_m3 <= no_m2; no_s3 <= no_s2;
            no_i4 <= no_i3; no_l4 <= no_l3; no_m4 <= no_m3; no_s4 <= no_s3;
            if (no_v0) begin
                no_phi_r  <= $signed(no_xi_r) * $signed({1'b0, inv_r[46:32]});
                no_pmid_r <= $signed(no_xi_r) * $signed({1'b0, inv_r[31:16]});
                no_plo_r  <= $signed(no_xi_r) * $signed({1'b0, inv_r[15:0]});
            end
            if (no_v1) begin
                no_pm_r      <= no_phi_ext + no_pmid_ext;
                no_plo_ext_r <= no_plo_ext;
            end
            if (no_v2) begin
                no_prod_r <= no_pm_r + no_plo_ext_r;
            end
            if (no_v3) begin
                no_t32_r <= no_t64[31:0];
            end
            if (no_v4) begin
                rq_valid_o <= 1'b1;
                rq_x_o     <= no_t32_r;
                rq_m_o     <= no_m4;
                rq_s_o     <= no_s4;
                rq_meta_o  <= {no_l4, no_i4};
            end

            // SwiGLU8: s0 (LUT cap) -> s0b (DSP A/B reg) -> s1 (DSP mul) -> s2 (fabric isolate) -> rq
            sw8_i0b <= sw8_i0; sw8_l0b <= sw8_l0;
            sw8_i1  <= sw8_i0b; sw8_l1 <= sw8_l0b;
            sw8_i2  <= sw8_i1;  sw8_l2 <= sw8_l1;
            sw8_y_r  <= sw8_y_s0;
            sw8_h3_r <= sw8_h3_s0;
            if (sw8_v0b) begin
                sw8_prod_r <= $signed(sw8_y_r) * $signed(sw8_h3_r);
            end
            if (sw8_v1) begin
                sw8_prod_s2 <= sw8_prod_r;
            end
            if (sw8_v2) begin
                rq_valid_o <= 1'b1;
                rq_x_o     <= {{8{sw8_prod_s2[23]}}, sw8_prod_s2};
                rq_m_o     <= rq_m_r;
                rq_s_o     <= rq_s_r;
                rq_meta_o  <= {sw8_l2, sw8_i2};
            end

            // SwiGLU16 Pass 1: s0 (prep) -> s1 (LUT0/1) -> s2 (dy) -> s3 (imul) -> s4 (iadd) -> s5 (mul) -> s6 (isolate) -> rq
            sw16_i1 <= sw16_i0; sw16_l1 <= sw16_l0; sw16_f1 <= sw16_f0; sw16_h1 <= sw16_h0;
            sw16_i2 <= sw16_i1; sw16_l2 <= sw16_l1; sw16_f2 <= sw16_f1; sw16_h2 <= sw16_h1;
            sw16_i3 <= sw16_i2; sw16_l3 <= sw16_l2; sw16_h3 <= sw16_h2;
            sw16_i4 <= sw16_i3; sw16_l4 <= sw16_l3; sw16_h4 <= sw16_h3;
            sw16_i5 <= sw16_i4; sw16_l5 <= sw16_l4;
            sw16_i6 <= sw16_i5; sw16_l6 <= sw16_l5;
            if (sw16_v0) begin
                sw16_y0_1 <= lut_mem[{1'b0, sw16_idx0}];
                sw16_y1_1 <= lut_mem2[{1'b0, sw16_idx0} + 9'd1];
            end
            if (sw16_v1) begin
                sw16_y0_2 <= sw16_y0_1;
                sw16_dy_2 <= {sw16_y1_1[15], sw16_y1_1} - {sw16_y0_1[15], sw16_y0_1};
            end
            if (sw16_v2) begin
                sw16_y0_3   <= sw16_y0_2;
                sw16_imul_3 <= $signed(sw16_dy_2) * $signed({1'b0, sw16_f2});
            end
            if (sw16_v3) begin
                sw16_silu_4 <= sw_silu_val;
            end
            if (sw16_v4) begin
                sw16_prod_5 <= $signed(sw16_silu_4) * $signed(sw16_h4);
            end
            if (sw16_v5) begin
                sw16_prod_s6 <= sw16_prod_5[31:0];
            end
            if (sw16_v6) begin
                rq_valid_o <= 1'b1;
                rq_x_o     <= sw16_prod_s6;
                rq_m_o     <= rq_m_r;
                rq_s_o     <= rq_s_r;
                rq_meta_o  <= {sw16_l6, 2'b00, sw16_i6};
            end

            // SwiGLU16 Pass 2: s0 (add half) -> s1 (shift) -> s2 (sat8) -> dir_wr
            sp2_i1 <= sp2_i0; sp2_l1 <= sp2_l0;
            sp2_i2 <= sp2_i1; sp2_l2 <= sp2_l1;
            if (sp2_v0) begin
                sp2_rnd1 <= sp2_rounded;
            end
            if (sp2_v1) begin
                sp2_out2 <= sat8(sp2_rnd1);
            end

            // Residual Add32: s0 (pre-round) -> s1 (shift) -> s2 (add64) -> s3 (sat32) -> dir_wr
            rs_i1 <= rs_i0; rs_l1 <= rs_l0; rs_x1 <= rs_x0;
            rs_i2 <= rs_i1; rs_l2 <= rs_l1;
            rs_i3 <= rs_i2; rs_l3 <= rs_l2;
            if (rs_v0) begin
                rs_dsh1 <= res_d_shifted;
            end
            if (rs_v1) begin
                rs_sum2 <= rs_x1 + rs_dsh1;
            end
            if (rs_v2) begin
                rs_sat3 <= sat32(rs_sum2);
            end

            // Direct write sink (RES_ADD32 & SWIGLU16 Pass 2 — mutually exclusive with rq_valid_i)
            if (rs_v3 || sp2_v2) begin
                if (dir_wr_flush) begin
                    sram_wr_en_o   <= 1'b1;
                    sram_wr_addr_o <= wr_beat_addr_r;
                    sram_wr_data_o <= dir_wr_beat;
                    sram_wr_strb_o <= dir_wr_strb;
                    wr_beat_addr_r <= wr_beat_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    wr_beat_buf_r  <= 128'd0;
                    wr_strb_buf_r  <= 16'd0;
                end else begin
                    wr_beat_buf_r <= dir_wr_beat;
                    wr_strb_buf_r <= dir_wr_strb;
                end
            end

            // Registered abs32 commit for SwiGLU16 Pass 1 max tracking
            if (rq_abs_v_r && (rq_abs_r > max_abs_r)) begin
                max_abs_r <= rq_abs_r;
            end

            // Register requant_pipe return (breaks out_o -> sat8 -> sram_wr_data_o)
            rq_r_v <= rq_valid_i;
            if (rq_valid_i) begin
                rq_r_out  <= rq_out_i;
                rq_r_s16  <= sat16(rq_out_i);
                rq_r_s8   <= sat8(rq_out_i);
                rq_r_meta <= rq_meta_i;
                if (op_r == OP_SWIGLU16DYN) begin
                    rq_abs_v_r <= 1'b1;
                    rq_abs_r   <= abs32(rq_out_i);
                end
            end

            // Concurrent requant_pipe output sink
            if (rq_r_v) begin
                if (nxt_wr_flush) begin
                    sram_wr_en_o   <= 1'b1;
                    sram_wr_addr_o <= wr_beat_addr_r;
                    sram_wr_data_o <= nxt_wr_beat;
                    sram_wr_strb_o <= nxt_wr_strb;
                    wr_beat_addr_r <= wr_beat_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    wr_beat_buf_r  <= 128'd0;
                    wr_strb_buf_r  <= 16'd0;
                end else begin
                    wr_beat_buf_r <= nxt_wr_beat;
                    wr_strb_buf_r <= nxt_wr_strb;
                end
                if (rq_r_meta[4]) begin
                    rq_drain_seen_last_r <= 1'b1;
                end
            end

            // ----------------------------------------------------------------
            // Main FSM
            // ----------------------------------------------------------------
            case (state)
                // ------------------------------------------------------------
                S_IDLE: begin
                    if (lut_chk_pend_r) begin
                        lut_chk_pend_r <= 1'b0;
                        if (lut_cache_hit_r) begin
                            state <= (op_r == OP_SWIGLU16DYN) ? S_SW16_P1_RD_H1 : S_SW8_RD_H1;
                        end else begin
                            tbl_is_lut          <= 1'b1;
                            tbl_wr_idx          <= 9'd0;
                            tbl_beats_rem       <= (op_r == OP_SWIGLU16DYN) ? 6'd33 : 6'd32;
                            cache_valid_r       <= 1'b0;
                            rd_cmd_valid_o      <= 1'b1;
                            rd_cmd_addr_o       <= ddr_addr_r;
                            rd_cmd_row_beats_o  <= (op_r == OP_SWIGLU16DYN) ? 24'd33 : 24'd32;
                            rd_cmd_row_stride_o <= 32'd0;
                            rd_cmd_num_rows_o   <= 16'd1;
                            dma_next_state      <= S_TBL_RECV;
                            state               <= S_DMA_CMD;
                        end
                    end else if (start_i) begin
                        op_r                 <= cfg_op_i;
                        act0_base_r          <= cfg_act0_i[ACT_AW+3:4];
                        act1_base_r          <= cfg_act1_i[ACT_AW+3:4];
                        act2_base_r          <= cfg_act2_i[ACT_AW+3:4];
                        tmp_base_r           <= cfg_tmp_act_i[ACT_AW+3:4];
                        size_r               <= cfg_size_i;
                        size_m1_r            <= cfg_size_i - 13'd1;
                        size_m2_r            <= cfg_size_i - 13'd2;
                        head_size_r          <= cfg_head_size_i;
                        half_head_r          <= cfg_head_size_i[7:1];
                        flag_r               <= cfg_flag_i;
                        ddr_addr_r           <= cfg_ddr_addr_i;
                        eps_or_shift_r       <= cfg_eps_or_shift_i;
                        rq_m_r               <= cfg_rq_m_i;
                        rq_s_r               <= cfg_rq_s_i;
                        idx_r                <= 13'd0;
                        head_base_r          <= 13'd0;
                        f_idx_r              <= 7'd0;
                        max_abs_r            <= 32'd0;
                        nrm_shift_r          <= 5'd0;
                        ss_r                 <= 64'd0;
                        wr_beat_buf_r        <= 128'd0;
                        wr_strb_buf_r        <= 16'd0;
                        rq_drain_seen_last_r <= 1'b0;
            rq_r_v               <= 1'b0;
            rq_r_out             <= 32'sd0;
            rq_r_s8              <= 8'd0;
            rq_r_meta            <= 5'd0;
                        err_r                <= 1'b0;
                        val_r                <= 30'd0;
                        tbl_is_rope          <= 1'b0;
                        tbl_is_lut           <= 1'b0;
                        wr_mode_i16_r        <= 1'b0;

                        case (cfg_op_i)
                            OP_RMSNORM: begin
                                wr_mode_i32_r  <= 1'b0;
                                wr_beat_addr_r <= cfg_act1_i[ACT_AW+3:4];
                                nrm_eps_term_r <= {32'd0, cfg_eps_or_shift_i};
                                state          <= cfg_flag_i ? S_NRM_MAX_RD : S_NRM_SS_RD;
                            end

                            OP_ROPE: begin
                                wr_mode_i32_r       <= 1'b0;
                                wr_beat_addr_r      <= cfg_act1_i[ACT_AW+3:4];
                                tbl_is_rope         <= 1'b1;
                                tbl_wr_idx          <= 9'd0;
                                tbl_beats_rem       <= {1'b0, rope_beats};
                                rd_cmd_valid_o      <= 1'b1;
                                rd_cmd_addr_o       <= cfg_ddr_addr_i;
                                rd_cmd_row_beats_o  <= {19'd0, rope_beats};
                                rd_cmd_row_stride_o <= 32'd0;
                                rd_cmd_num_rows_o   <= 16'd1;
                                dma_next_state      <= S_TBL_RECV;
                                state               <= S_DMA_CMD;
                            end

                            OP_SWIGLU8: begin
                                wr_mode_i32_r   <= 1'b0;
                                wr_beat_addr_r  <= cfg_act2_i[ACT_AW+3:4];
                                lut_cache_hit_r <= cache_valid_r && (cache_ddr_addr_r == cfg_ddr_addr_i) && (cache_is257_r == lut_is257_req);
                                lut_chk_pend_r  <= 1'b1;
                            end

                            OP_SWIGLU16DYN: begin
                                wr_mode_i32_r   <= 1'b1;
                                wr_beat_addr_r  <= cfg_tmp_act_i[ACT_AW+3:4];
                                lut_cache_hit_r <= cache_valid_r && (cache_ddr_addr_r == cfg_ddr_addr_i) && (cache_is257_r == lut_is257_req);
                                lut_chk_pend_r  <= 1'b1;
                            end

                            OP_RES_ADD32: begin
                                wr_mode_i32_r  <= 1'b1;
                                wr_beat_addr_r <= cfg_act0_i[ACT_AW+3:4];
                                res_half_r     <= (cfg_eps_or_shift_i > 32'sd0) ?
                                                  (64'sd1 <<< (cfg_eps_or_shift_i[4:0] - 5'd1)) : 64'sd0;
                                res_sh_pos_r   <= (cfg_eps_or_shift_i > 32'sd0);
                                res_sh_zero_r  <= (cfg_eps_or_shift_i == 32'sd0);
                                if (cfg_flag_i) begin
                                    rd_cmd_valid_o      <= 1'b1;
                                    rd_cmd_addr_o       <= cfg_ddr_addr_i;
                                    rd_cmd_row_beats_o  <= {13'd0, ((cfg_size_i + 13'd3) >> 2)};
                                    rd_cmd_row_stride_o <= 32'd0;
                                    rd_cmd_num_rows_o   <= 16'd1;
                                    dma_next_state      <= S_RES_RD_X;
                                    state               <= S_DMA_CMD;
                                end else begin
                                    state <= S_RES_RD_X;
                                end
                            end

                            OP_REQUANT: begin
                                wr_mode_i32_r  <= 1'b0;
                                wr_beat_addr_r <= cfg_act1_i[ACT_AW+3:4];
                                state          <= S_RQ_RD;
                            end

                            OP_EMBED: begin
                                wr_mode_i32_r       <= cfg_flag_i;
                                wr_mode_i16_r       <= !cfg_flag_i;
                                wr_beat_addr_r      <= cfg_act0_i[ACT_AW+3:4];
                                rd_cmd_valid_o      <= 1'b1;
                                rd_cmd_addr_o       <= cfg_ddr_addr_i;
                                rd_cmd_row_beats_o  <= {15'd0, ((cfg_size_i + 13'd15) >> 4)};
                                rd_cmd_row_stride_o <= 32'd0;
                                rd_cmd_num_rows_o   <= 16'd1;
                                dma_next_state      <= S_EMB_DMA;
                                state               <= S_DMA_CMD;
                            end

                            default: begin
                                state <= S_FINISH;
                            end
                        endcase
                    end
                end

                // ------------------------------------------------------------
                // DMA handshake & error/completion drain
                // ------------------------------------------------------------
                S_DMA_CMD: begin
                    if (rd_cmd_valid_o && rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        state          <= dma_next_state;
                    end
                end

                S_DMA_DRAIN: begin
                    if (!rd_busy_r && !rd_out_valid_i) begin
                        state <= S_FINISH;
                    end
                end

                // ------------------------------------------------------------
                // Table load (RoPE cos_sin / SwiGLU LUT256 / LUT257)
                // ------------------------------------------------------------
                S_TBL_RECV: begin
                    if (rd_out_valid_i) begin
                        dma_beat_r <= rd_out_data_i;
                        unpack_cnt <= 3'd0;
                        state      <= S_TBL_UNPACK;
                    end
                end

                S_TBL_UNPACK: begin
                    if (tbl_is_rope) begin
                        cs_mem[tbl_wr_idx[6:0]] <= $signed(dma_beat_r[16*unpack_cnt +: 16]);
                    end else begin
                        lut_mem[tbl_wr_idx]  <= $signed(dma_beat_r[16*unpack_cnt +: 16]);
                        lut_mem2[tbl_wr_idx] <= $signed(dma_beat_r[16*unpack_cnt +: 16]);
                    end
                    tbl_wr_idx <= tbl_wr_idx + 9'd1;
                    if (unpack_cnt == 3'd7) begin
                        if (tbl_beats_rem == 6'd1) begin
                            tbl_beats_rem <= 6'd0;
                            if (err_r || rd_err_i) begin
                                cache_valid_r <= tbl_is_lut ? 1'b0 : cache_valid_r;
                                tbl_is_lut    <= 1'b0;
                                tbl_is_rope   <= 1'b0;
                                rd_busy_r     <= 1'b1;
                                state         <= S_DMA_DRAIN;
                            end else if (tbl_is_rope) begin
                                tbl_is_rope <= 1'b0;
                                state       <= S_ROPE_RD;
                            end else begin
                                tbl_is_lut       <= 1'b0;
                                cache_valid_r    <= 1'b1;
                                cache_ddr_addr_r <= ddr_addr_r;
                                cache_is257_r    <= (op_r == OP_SWIGLU16DYN);
                                state            <= (op_r == OP_SWIGLU16DYN) ? S_SW16_P1_RD_H1 : S_SW8_RD_H1;
                            end
                        end else begin
                            tbl_beats_rem <= tbl_beats_rem - 6'd1;
                            state         <= S_TBL_RECV;
                        end
                    end else begin
                        unpack_cnt <= unpack_cnt + 3'd1;
                    end
                end

                // ------------------------------------------------------------
                // op 0: VEC_RMSNORM (pipelined MAX / SS / OUT at 1 elem/cyc)
                // ------------------------------------------------------------
                S_NRM_MAX_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_NRM_MAX_WAIT;
                end

                S_NRM_MAX_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_NRM_MAX_ISS;
                    end
                end

                S_NRM_MAX_ISS: begin
                    nrm_max_v_r   <= 1'b1;
                    nrm_max_abs_r <= abs32(cur_a_i32);
                    if (is_last_elem) begin
                        idx_r <= 13'd0;
                        state <= S_NRM_MAX_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_NRM_MAX_RD;
                        end
                    end
                end

                S_NRM_MAX_DRAIN: begin
                    if (!nrm_max_v_r) begin
                        state <= S_NRM_CLZ;
                    end
                end

                S_NRM_CLZ: begin
                    clz_r <= clz32(max_abs_r);
                    state <= S_NRM_SHIFT;
                end

                S_NRM_SHIFT: begin
                    nrm_shift_r <= nrm_sh_calc;
                    state       <= S_NRM_EPS;
                end

                S_NRM_EPS: begin
                    nrm_eps_term_r <= nrm_eps_term;
                    idx_r          <= 13'd0;
                    state          <= S_NRM_SS_RD;
                end

                S_NRM_SS_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + (flag_r ? idx_beat_i32 : idx_beat_i16);
                    state          <= S_NRM_SS_WAIT;
                end

                S_NRM_SS_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_NRM_SS_ISS;
                    end
                end

                S_NRM_SS_ISS: begin
                    ss_v0 <= 1'b1;
                    if (flag_r) begin
                        ss_xi_r <= (nrm_shift_r > 5'd0) ? $signed(cur_a_i32 >>> nrm_shift_r) : cur_a_i32[16:0];
                    end else begin
                        ss_xi_r <= {cur_a_i16[15], cur_a_i16};
                    end
                    if (is_last_elem) begin
                        idx_r <= 13'd0;
                        state <= S_NRM_SS_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (flag_r ? (idx_r[1:0] == 2'd3) : (idx_r[2:0] == 3'd7)) begin
                            state <= S_NRM_SS_RD;
                        end
                    end
                end

                S_NRM_SS_DRAIN: begin
                    if (!ss_v0 && !ss_v1) begin
                        div_start_o <= 1'b1;
                        div_num_o   <= ss_r << 16;
                        div_den_o   <= {19'd0, size_r};
                        state       <= S_NRM_WAIT_MEAN;
                    end
                end

                S_NRM_WAIT_MEAN: begin
                    if (div_done_i) begin
                        sqrt_start_o <= 1'b1;
                        sqrt_x_o     <= div_q_i + nrm_eps_term_r;
                        state        <= S_NRM_WAIT_SQRT;
                    end
                end

                S_NRM_WAIT_SQRT: begin
                    if (sqrt_done_i) begin
                        div_start_o <= 1'b1;
                        div_num_o   <= 64'd1 << 46;
                        div_den_o   <= (sqrt_res_i == 32'd0) ? 32'd1 : sqrt_res_i;
                        state       <= S_NRM_WAIT_INV;
                    end
                end

                S_NRM_WAIT_INV: begin
                    if (div_done_i) begin
                        inv_r               <= div_q_i[46:0];
                        rd_cmd_valid_o      <= 1'b1;
                        rd_cmd_addr_o       <= ddr_addr_r;
                        rd_cmd_row_beats_o  <= {12'd0, nrm_rq_beats};
                        rd_cmd_row_stride_o <= 32'd0;
                        rd_cmd_num_rows_o   <= 16'd1;
                        dma_next_state      <= S_NRM_OUT_RD;
                        state               <= S_DMA_CMD;
                    end
                end

                S_NRM_OUT_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + (flag_r ? idx_beat_i32 : idx_beat_i16);
                    state          <= S_NRM_OUT_WAIT;
                end

                S_NRM_OUT_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= idx_r[0] ? S_NRM_OUT_ISS : S_NRM_OUT_DMA;
                    end
                end

                S_NRM_OUT_DMA: begin
                    if (rd_out_valid_i) begin
                        dma_beat_r <= rd_out_data_i;
                        state      <= S_NRM_OUT_ISS;
                    end
                end

                S_NRM_OUT_ISS: begin
                    no_v0 <= 1'b1;
                    no_i0 <= idx_r[3:0];
                    no_l0 <= is_last_elem;
                    if (flag_r) begin
                        no_xi_r <= (nrm_shift_r > 5'd0) ? $signed(cur_a_i32 >>> nrm_shift_r) : cur_a_i32[16:0];
                    end else begin
                        no_xi_r <= {cur_a_i16[15], cur_a_i16};
                    end
                    no_m0 <= idx_r[0] ? $signed(dma_beat_r[95:64])  : $signed(dma_beat_r[31:0]);
                    no_s0 <= idx_r[0] ? dma_beat_r[127:96]          : dma_beat_r[63:32];

                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (flag_r ? (idx_r[1:0] == 2'd3) : (idx_r[2:0] == 3'd7)) begin
                            state <= S_NRM_OUT_RD;
                        end else if (idx_r[0]) begin
                            state <= S_NRM_OUT_DMA;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 1: VEC_ROPE
                // ------------------------------------------------------------
                S_ROPE_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i16;
                    state          <= S_ROPE_WAIT;
                end

                S_ROPE_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_ROPE_LD_C;
                    end
                end

                S_ROPE_LD_C: begin
                    rope_a_r <= cur_a_i16;
                    rope_b_r <= cur_rope_b;
                    rope_c_r <= cs_mem[f_idx_r];
                    state    <= S_ROPE_LD_S;
                end

                S_ROPE_LD_S: begin
                    rope_s_r <= cs_mem[half_head_r + f_idx_r];
                    state    <= S_ROPE_MUL;
                end

                S_ROPE_MUL: begin
                    rope_ac_r <= $signed(rope_a_r) * $signed(rope_c_r);
                    rope_bs_r <= $signed(rope_b_r) * $signed(rope_s_r);
                    rope_as_r <= $signed(rope_a_r) * $signed(rope_s_r);
                    rope_bc_r <= $signed(rope_b_r) * $signed(rope_c_r);
                    state     <= S_ROPE_PUSH0;
                end

                S_ROPE_PUSH0: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= rope_ac_r - rope_bs_r;
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {1'b0, idx_r[3:0]};
                    state      <= S_ROPE_PUSH1;
                end

                S_ROPE_PUSH1: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= rope_as_r + rope_bc_r;
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {is_last_rope_pair, idx_r[3:1], 1'b1};
                    if (is_last_rope_pair) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd2;
                        if (f_idx_r + 7'd1 == half_head_r) begin
                            f_idx_r     <= 7'd0;
                            head_base_r <= head_base_r + {5'd0, head_size_r};
                        end else begin
                            f_idx_r <= f_idx_r + 7'd1;
                        end
                        if (idx_r[2:1] == 2'd3) begin
                            state <= S_ROPE_RD;
                        end else begin
                            state <= S_ROPE_LD_C;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 2: VEC_SWIGLU8 (pipelined at 1 elem/cyc)
                // ------------------------------------------------------------
                S_SW8_RD_H1: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i8;
                    state          <= S_SW8_WAIT_H1;
                end

                S_SW8_WAIT_H1: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_SW8_RD_H3;
                    end
                end

                S_SW8_RD_H3: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i8;
                    state          <= S_SW8_WAIT_H3;
                end

                S_SW8_WAIT_H3: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_b_r       <= sram_rd_cap_r;
                        state          <= S_SW8_ISS;
                    end
                end

                S_SW8_ISS: begin
                    sw8_v0   <= 1'b1;
                    sw8_i0   <= idx_r[3:0];
                    sw8_l0   <= is_last_elem;
                    sw8_y_s0  <= lut_mem[{1'b0, sw8_idx_s[7:0]}];
                    sw8_h3_s0 <= cur_b_i8;
                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[3:0] == 4'd15) begin
                            state <= S_SW8_RD_H1;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 3: VEC_SWIGLU16_DYN (Pass 1 & 2 pipelined at 1 elem/cyc)
                // ------------------------------------------------------------
                S_SW16_P1_RD_H1: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i16;
                    state          <= S_SW16_P1_WAIT_H1;
                end

                S_SW16_P1_WAIT_H1: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_SW16_P1_RD_H3;
                    end
                end

                S_SW16_P1_RD_H3: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i16;
                    state          <= S_SW16_P1_WAIT_H3;
                end

                S_SW16_P1_WAIT_H3: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_b_r       <= sram_rd_cap_r;
                        state          <= S_SW16_P1_ISS;
                    end
                end

                S_SW16_P1_ISS: begin
                    sw16_v0   <= 1'b1;
                    sw16_i0   <= idx_r[1:0];
                    sw16_l0   <= is_last_elem;
                    sw16_idx0 <= sw_u17[15:8];
                    sw16_f0   <= sw_u17[7:0];
                    sw16_h0   <= cur_b_i16;
                    if (is_last_elem) begin
                        state <= S_SW16_DRAIN_P1;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[2:0] == 3'd7) begin
                            state <= S_SW16_P1_RD_H1;
                        end
                    end
                end

                S_SW16_DRAIN_P1: begin
                    if (rq_drain_seen_last_r && !rq_abs_v_r) begin
                        rq_drain_seen_last_r <= 1'b0;
            rq_r_v               <= 1'b0;
            rq_r_out             <= 32'sd0;
            rq_r_s8              <= 8'd0;
            rq_r_meta            <= 5'd0;
                        state                <= S_SW16_CLZ;
                    end
                end

                S_SW16_CLZ: begin
                    clz_r <= clz32(max_abs_r);
                    state <= S_SW16_CALC_SH;
                end

                S_SW16_CALC_SH: begin
                    sw_shift_out_r <= sw_sh_clamp;
                    sw16_half32_r  <= (sw_sh_clamp == 5'd0) ? 32'sd0 : (32'sd1 <<< (sw_sh_clamp - 5'd1));
                    val_r          <= {{24{sw_hp_k_calc[5]}}, sw_hp_k_calc};
                    wr_mode_i32_r  <= 1'b0;
                    wr_beat_addr_r <= act2_base_r;
                    wr_beat_buf_r  <= 128'd0;
                    wr_strb_buf_r  <= 16'd0;
                    idx_r          <= 13'd0;
                    state          <= S_SW16_P2_RD;
                end

                S_SW16_P2_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= tmp_base_r + idx_beat_i32;
                    state          <= S_SW16_P2_WAIT;
                end

                S_SW16_P2_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_SW16_P2_ISS;
                    end
                end

                S_SW16_P2_ISS: begin
                    sp2_v0   <= 1'b1;
                    sp2_i0   <= idx_r[3:0];
                    sp2_l0   <= is_last_elem;
                    sp2_raw0 <= cur_a_i32;
                    sp2_sum0 <= cur_a_i32 + sw16_half32_r;
                    if (is_last_elem) begin
                        state <= S_SW16_P2_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_SW16_P2_RD;
                        end
                    end
                end

                S_SW16_P2_DRAIN: begin
                    if (!sp2_v0 && !sp2_v1 && !sp2_v2) begin
                        state <= S_FINISH;
                    end
                end

                // ------------------------------------------------------------
                // op 4: VEC_RES_ADD32 (pipelined at 1 elem/cyc)
                // ------------------------------------------------------------
                S_RES_RD_X: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_RES_WAIT_X;
                end

                S_RES_WAIT_X: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= flag_r ? S_RES_DMA_D : S_RES_RD_D;
                    end
                end

                S_RES_RD_D: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i32;
                    state          <= S_RES_WAIT_D;
                end

                S_RES_WAIT_D: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_b_r       <= sram_rd_cap_r;
                        state          <= S_RES_ISS;
                    end
                end

                S_RES_DMA_D: begin
                    if (rd_out_valid_i) begin
                        beat_b_r <= rd_out_data_i;
                        state    <= S_RES_ISS;
                    end
                end

                S_RES_ISS: begin
                    rs_v0    <= 1'b1;
                    rs_i0    <= idx_r[1:0];
                    rs_l0    <= is_last_elem;
                    rs_x0    <= res_x64;
                    rs_dpre0 <= res_sh_pos_r ? (res_d64 + res_half_r) : res_d64;
                    if (is_last_elem) begin
                        state <= S_RES_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_RES_RD_X;
                        end
                    end
                end

                S_RES_DRAIN: begin
                    if (!rs_v0 && !rs_v1 && !rs_v2 && !rs_v3) begin
                        rd_busy_r <= 1'b1;
                        state     <= flag_r ? S_DMA_DRAIN : S_FINISH;
                    end
                end

                // ------------------------------------------------------------
                // op 5: VEC_REQUANT (int32 -> int8, 1 elem/cyc)
                // ------------------------------------------------------------
                S_RQ_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_RQ_WAIT;
                end

                S_RQ_WAIT: begin
                    if (sram_rd_wait_r < 2'd2) begin
                        sram_rd_wait_r <= sram_rd_wait_r + 2'd1;
                    end else begin
                        sram_rd_wait_r <= 2'd0;
                        beat_a_r       <= sram_rd_cap_r;
                        state          <= S_RQ_PUSH;
                    end
                end

                S_RQ_PUSH: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= cur_a_i32;
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {is_last_elem, idx_r[3:0]};
                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_RQ_RD;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 6: VEC_EMBED (DDR int8 -> requant -> sat16/int32 in act_sram)
                // ------------------------------------------------------------
                S_EMB_DMA: begin
                    if (rd_out_valid_i) begin
                        beat_a_r <= rd_out_data_i;
                        state    <= S_EMB_PUSH;
                    end
                end

                S_EMB_PUSH: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= {{24{cur_a_i8[7]}}, cur_a_i8};
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {is_last_elem, idx_r[3:0]};
                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[3:0] == 4'd15) begin
                            state <= S_EMB_DMA;
                        end
                    end
                end

                // ------------------------------------------------------------
                // Shared requant_pipe drain + DMA quiesce
                // ------------------------------------------------------------
                S_WAIT_RQ_DRAIN: begin
                    if (rq_drain_seen_last_r) begin
                        if (op_r == OP_RMSNORM || op_r == OP_EMBED) begin
                            rd_busy_r <= 1'b1;
                            state     <= S_DMA_DRAIN;
                        end else begin
                            state <= S_FINISH;
                        end
                    end
                end

                S_FINISH: begin
                    done_o <= 1'b1;
                    err_o  <= err_r;
                    val_o  <= err_r ? 30'd0 : val_r;
                    state  <= S_IDLE;
                end

                default: begin
                    state <= S_FINISH;
                end
            endcase
        end
    end

endmodule
