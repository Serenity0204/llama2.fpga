`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Streaming Elementwise / LUT Vector Datapath (vec_dp, NPU v6 Phase 3).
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
// Features:
//   - Tagged LUT cache ({cache_valid, cache_ddr_addr, cache_is257}) skips DMA
//     reload on repeated calls with the same LUT address.
//   - Tail-byte masking on sram_wr_strb handles ANY size >= 1 (including
//     stories260K hiddenDim = 172) without corrupting adjacent SRAM bytes.
//   - Full AXI SLVERR drain & LUT cache invalidation on error.
//   - Shares 1 external requant_pipe + 1 external vec_math unit.
//////////////////////////////////////////////////////////////////////////////////

module vec_dp #(
    parameter integer ACT_AW = 12
) (
    input  wire               clk,
    input  wire               rst_n,

    // Control interface
    input  wire               start_i,
    input  wire [2:0]         cfg_op_i,
    input  wire [15:0]        cfg_act0_i,
    input  wire [15:0]        cfg_act1_i,
    input  wire [15:0]        cfg_act2_i,
    input  wire [15:0]        cfg_tmp_act_i,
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
    //   - RoPE cos_sin_buf (128 x 16b for max headSize = 128)
    // ------------------------------------------------------------------------
    reg        cache_valid_r;
    reg [31:0] cache_ddr_addr_r;
    reg        cache_is257_r;

    (* ram_style = "distributed" *) reg signed [15:0] lut_mem [0:263];
    (* ram_style = "distributed" *) reg signed [15:0] cs_mem  [0:127];

    // ------------------------------------------------------------------------
    // FSM states (7-bit encoding, dedicated state per step)
    // ------------------------------------------------------------------------
    localparam [6:0]
        S_IDLE            = 7'd0,
        S_DMA_CMD         = 7'd1,
        S_DMA_DRAIN       = 7'd2,
        S_TBL_RECV        = 7'd3,
        S_TBL_UNPACK      = 7'd4,
        // op 0: VEC_RMSNORM
        S_NRM_MAX_RD      = 7'd5,
        S_NRM_MAX_WAIT    = 7'd6,
        S_NRM_MAX_PROC    = 7'd7,
        S_NRM_SHIFT       = 7'd8,
        S_NRM_SS_RD       = 7'd9,
        S_NRM_SS_WAIT     = 7'd10,
        S_NRM_SS_PROC     = 7'd11,
        S_NRM_SS_MUL      = 7'd12,
        S_NRM_SS_ACC      = 7'd13,
        S_NRM_WAIT_MEAN   = 7'd14,
        S_NRM_WAIT_SQRT   = 7'd15,
        S_NRM_WAIT_INV    = 7'd16,
        S_NRM_OUT_RD      = 7'd17,
        S_NRM_OUT_WAIT    = 7'd18,
        S_NRM_OUT_DMA     = 7'd19,
        S_NRM_OUT_SEL     = 7'd20,
        S_NRM_OUT_MUL1    = 7'd21,
        S_NRM_OUT_MUL2    = 7'd22,
        S_NRM_OUT_PUSH    = 7'd23,
        // op 1: VEC_ROPE
        S_ROPE_RD         = 7'd24,
        S_ROPE_WAIT       = 7'd25,
        S_ROPE_LD_C       = 7'd26,
        S_ROPE_LD_S       = 7'd27,
        S_ROPE_MUL        = 7'd28,
        S_ROPE_PUSH0      = 7'd29,
        S_ROPE_PUSH1      = 7'd30,
        // op 2: VEC_SWIGLU8
        S_SW8_RD_H1       = 7'd31,
        S_SW8_WAIT_H1     = 7'd32,
        S_SW8_RD_H3       = 7'd33,
        S_SW8_WAIT_H3     = 7'd34,
        S_SW8_LUT         = 7'd35,
        S_SW8_MUL         = 7'd36,
        S_SW8_PUSH        = 7'd37,
        // op 3: VEC_SWIGLU16_DYN
        S_SW16_P1_RD_H1   = 7'd38,
        S_SW16_P1_WAIT_H1 = 7'd39,
        S_SW16_P1_RD_H3   = 7'd40,
        S_SW16_P1_WAIT_H3 = 7'd41,
        S_SW16_P1_PREP    = 7'd42,
        S_SW16_P1_LUT0    = 7'd43,
        S_SW16_P1_LUT1    = 7'd44,
        S_SW16_P1_INTERP  = 7'd45,
        S_SW16_P1_MUL     = 7'd46,
        S_SW16_P1_PUSH    = 7'd47,
        S_SW16_DRAIN_P1   = 7'd48,
        S_SW16_CALC_SH    = 7'd49,
        S_SW16_P2_RD      = 7'd50,
        S_SW16_P2_WAIT    = 7'd51,
        S_SW16_P2_RND     = 7'd52,
        S_SW16_P2_PROC    = 7'd53,
        // op 4: VEC_RES_ADD32
        S_RES_RD_X        = 7'd54,
        S_RES_WAIT_X      = 7'd55,
        S_RES_RD_D        = 7'd56,
        S_RES_WAIT_D      = 7'd57,
        S_RES_DMA_D       = 7'd58,
        S_RES_SHIFT       = 7'd59,
        S_RES_PROC        = 7'd60,
        // op 5: VEC_REQUANT
        S_RQ_RD           = 7'd61,
        S_RQ_WAIT         = 7'd62,
        S_RQ_PUSH         = 7'd63,
        // Drain & finish
        S_WAIT_RQ_DRAIN   = 7'd64,
        S_FINISH          = 7'd65;

    reg [6:0] state;
    reg [6:0] dma_next_state;

    // Latched config copies
    reg [2:0]         op_r;
    reg [ACT_AW-1:0]  act0_base_r, act1_base_r, act2_base_r, tmp_base_r;
    reg [12:0]        size_r;
    reg [7:0]         head_size_r;
    reg [6:0]         half_head_r;
    reg               flag_r;
    reg [31:0]        ddr_addr_r;
    reg signed [31:0] eps_or_shift_r;
    reg signed [31:0] rq_m_r;
    reg [31:0]        rq_s_r;

    // Loop & staging registers
    reg [12:0]  idx_r;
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

    // RMSNorm registers
    reg [31:0]        max_abs_r;
    reg [4:0]         nrm_shift_r;
    reg [63:0]        ss_r;
    reg signed [16:0] xi_s_r;
    (* use_dsp = "yes" *) reg [33:0] xi_sq_r;
    reg [46:0]        inv_r;
    (* use_dsp = "yes" *) reg signed [32:0] p_hi_r;
    (* use_dsp = "yes" *) reg signed [33:0] p_mid_r;
    (* use_dsp = "yes" *) reg signed [33:0] p_lo_r;
    reg signed [63:0] nrm_prod_r;
    reg signed [31:0] nrm_rq_m_r;
    reg [31:0]        nrm_rq_s_r;

    // RoPE registers
    reg signed [15:0] rope_a_r, rope_b_r, rope_c_r, rope_s_r;
    (* use_dsp = "yes" *) reg signed [31:0] rope_ac_r, rope_bs_r, rope_as_r, rope_bc_r;

    // SwiGLU registers
    reg signed [15:0] sw_y0_r, sw_y1_r, sw_h3_r;
    reg signed [7:0]  sw8_h3_r;
    reg [7:0]         sw_idx_r;
    reg [7:0]         sw_frac_r;
    reg signed [17:0] sw_silu_r;
    (* use_dsp = "yes" *) reg signed [33:0] sw_prod_r;
    reg [4:0]         sw_shift_out_r;
    reg signed [31:0] sw16_half32_r;
    reg [7:0]         sw16_out8_r;

    // Residual Add32 pipeline registers (breaks 64b shift+round+add+sat32 path)
    reg signed [63:0] res_half_r;
    reg signed [63:0] res_x64_r;
    reg signed [63:0] res_d_shifted_r;

    // Output writer registers
    reg              wr_mode_i32_r;
    reg [ACT_AW-1:0] wr_beat_addr_r;
    reg [127:0]      wr_beat_buf_r;
    reg [15:0]       wr_strb_buf_r;
    reg              rq_drain_seen_last_r;
    reg              sram_rd_wait_r;
    reg              err_r;
    reg [29:0]       val_r;

    // Combinational FWFT ready handshake (exact 1-to-1 beat pop with axi_rd_dma)
    assign rd_out_ready_o = (state == S_TBL_RECV) || (state == S_NRM_OUT_DMA) ||
                            (state == S_RES_DMA_D) || (state == S_DMA_DRAIN);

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

    wire is_last_elem      = (idx_r + 13'd1 == size_r);
    wire is_last_rope_pair = (idx_r + 13'd2 == size_r);

    // Beat counts
    wire [12:0] size_p1      = size_r + 13'd1;
    wire [12:0] size_p3      = size_r + 13'd3;
    wire [11:0] nrm_rq_beats = size_p1[12:1];
    wire [10:0] res_d_beats  = size_p3[12:2];
    wire [7:0]  hs_p7        = cfg_head_size_i + 8'd7;
    wire [4:0]  rope_beats   = hs_p7[7:3];

    // RMSNorm partial-product combine & shift
    wire signed [63:0] nrm_p_hi_ext  = {p_hi_r[31:0], 32'd0};
    wire signed [63:0] nrm_p_mid_ext = {{14{p_mid_r[33]}}, p_mid_r, 16'd0};
    wire signed [63:0] nrm_p_lo_ext  = {{30{p_lo_r[33]}}, p_lo_r};
    wire signed [63:0] nrm_t64       = (nrm_prod_r + 64'sd2097152) >>> 22;

    wire [5:0]  nrm_clz      = clz32(max_abs_r);
    wire [4:0]  nrm_sh_calc  = (max_abs_r > 32'd32767) ? (5'd17 - nrm_clz[4:0]) : 5'd0;
    wire [5:0]  nrm_sh_x2    = {nrm_shift_r, 1'b0};
    wire [63:0] nrm_eps_term = (nrm_sh_x2 < 6'd32) ? ({32'd0, eps_or_shift_r} >> nrm_sh_x2[4:0]) : 64'd0;

    // SwiGLU8 LUT index: int8(h1) + 128 in [0..255]
    wire signed [8:0] sw8_idx_s = {cur_a_i8[7], cur_a_i8} + 9'sd128;

    // SwiGLU16 PWL math
    wire [16:0]        sw_u17        = {cur_a_i16[15], cur_a_i16} + 17'sd32768;
    wire signed [16:0] sw_dy         = {sw_y1_r[15], sw_y1_r} - {sw_y0_r[15], sw_y0_r};
    wire signed [25:0] sw_interp_num = $signed(sw_dy) * $signed({1'b0, sw_frac_r}) + 26'sd128;
    wire signed [17:0] sw_silu_val   = $signed({{2{sw_y0_r[15]}}, sw_y0_r}) + $signed(sw_interp_num[25:8]);

    wire [5:0]        sw_clz       = clz32(max_abs_r);
    wire [5:0]        sw_sh_raw    = (max_abs_r > 32'd127) ? (6'd25 - sw_clz) : 6'd0;
    wire [4:0]        sw_sh_clamp  = (sw_sh_raw > 6'd24) ? 5'd24 : sw_sh_raw[4:0];
    wire signed [5:0] sw_hp_k_calc = 6'sd12 - $signed({1'b0, sw_sh_clamp});

    // SwiGLU16 Pass 2 rounding (matches C++ int32_t (tmp + half) >> shiftOut)
    wire signed [31:0] sw16_sum32   = cur_a_i32 + sw16_half32_r;
    wire signed [31:0] sw16_rounded = (sw_shift_out_r == 5'd0) ? cur_a_i32 : (sw16_sum32 >>> sw_shift_out_r);
    wire [7:0]         sw16_out8    = sat8(sw16_rounded);

    // Residual Add32 math (stage 1: shift/round, stage 2: add + sat32)
    wire signed [63:0] res_x64 = {{32{cur_a_i32[31]}}, cur_a_i32};
    wire signed [63:0] res_d64 = {{32{cur_b_i32[31]}}, cur_b_i32};
    wire [4:0]         res_sh_neg = (~eps_or_shift_r[4:0]) + 5'd1;
    reg  signed [63:0] res_d_shifted;
    wire signed [63:0] res_sum64 = res_x64_r + res_d_shifted_r;
    wire [31:0]        res_out32 = sat32(res_sum64);
    always @(*) begin
        if (eps_or_shift_r > 32'sd0) begin
            res_d_shifted = (res_d64 + res_half_r) >>> eps_or_shift_r[4:0];
        end else if (eps_or_shift_r == 32'sd0) begin
            res_d_shifted = res_d64;
        end else begin
            res_d_shifted = res_d64 <<< res_sh_neg;
        end
    end

    // Requant pipe output staging (combinational)
    reg [127:0] nxt_wr_beat;
    reg [15:0]  nxt_wr_strb;
    reg         nxt_wr_flush;
    always @(*) begin
        nxt_wr_beat  = wr_beat_buf_r;
        nxt_wr_strb  = wr_strb_buf_r;
        nxt_wr_flush = 1'b0;
        if (rq_valid_i) begin
            if (wr_mode_i32_r) begin
                nxt_wr_beat[32*rq_meta_i[1:0] +: 32] = rq_out_i;
                nxt_wr_strb[4*rq_meta_i[1:0] +: 4]   = 4'hF;
                nxt_wr_flush = (rq_meta_i[1:0] == 2'd3) || rq_meta_i[4];
            end else begin
                nxt_wr_beat[8*rq_meta_i[3:0] +: 8] = sat8(rq_out_i);
                nxt_wr_strb[rq_meta_i[3:0]]        = 1'b1;
                nxt_wr_flush = (rq_meta_i[3:0] == 4'd15) || rq_meta_i[4];
            end
        end
    end

    // Direct write staging (for RES_ADD32 & SWIGLU16 Pass 2)
    reg [127:0] dir_wr_beat;
    reg [15:0]  dir_wr_strb;
    reg         dir_wr_flush;
    always @(*) begin
        dir_wr_beat  = wr_beat_buf_r;
        dir_wr_strb  = wr_strb_buf_r;
        dir_wr_flush = 1'b0;
        if (state == S_RES_PROC) begin
            dir_wr_beat[32*idx_r[1:0] +: 32] = res_out32;
            dir_wr_strb[4*idx_r[1:0] +: 4]   = 4'hF;
            dir_wr_flush = (idx_r[1:0] == 2'd3) || is_last_elem;
        end else if (state == S_SW16_P2_PROC) begin
            dir_wr_beat[8*idx_r[3:0] +: 8] = sw16_out8_r;
            dir_wr_strb[idx_r[3:0]]        = 1'b1;
            dir_wr_flush = (idx_r[3:0] == 4'd15) || is_last_elem;
        end
    end

    // Zero-extended SRAM beat offsets from 13-bit element index idx_r (0..4095)
    wire [ACT_AW-1:0] idx_beat_i32 = {{(ACT_AW-11){1'b0}}, idx_r[12:2]};
    wire [ACT_AW-1:0] idx_beat_i16 = {{(ACT_AW-10){1'b0}}, idx_r[12:3]};
    wire [ACT_AW-1:0] idx_beat_i8  = {{(ACT_AW-9){1'b0}},  idx_r[12:4]};

    // LUT cache tag compare
    wire lut_is257_req = (cfg_op_i == OP_SWIGLU16DYN);
    wire lut_cache_hit = cache_valid_r &&
                         (cache_ddr_addr_r == cfg_ddr_addr_i) &&
                         (cache_is257_r == lut_is257_req);

    // ------------------------------------------------------------------------
    // Sequential FSM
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
            op_r                 <= 3'd0;
            act0_base_r          <= {ACT_AW{1'b0}};
            act1_base_r          <= {ACT_AW{1'b0}};
            act2_base_r          <= {ACT_AW{1'b0}};
            tmp_base_r           <= {ACT_AW{1'b0}};
            size_r               <= 13'd0;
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
            nrm_shift_r          <= 5'd0;
            ss_r                 <= 64'd0;
            xi_s_r               <= 17'sd0;
            xi_sq_r              <= 34'd0;
            inv_r                <= 47'd0;
            p_hi_r               <= 33'sd0;
            p_mid_r              <= 34'sd0;
            p_lo_r               <= 34'sd0;
            nrm_prod_r           <= 64'd0;
            nrm_rq_m_r           <= 32'sd0;
            nrm_rq_s_r           <= 32'd0;
            rope_a_r             <= 16'sd0;
            rope_b_r             <= 16'sd0;
            rope_c_r             <= 16'sd0;
            rope_s_r             <= 16'sd0;
            rope_ac_r            <= 32'sd0;
            rope_bs_r            <= 32'sd0;
            rope_as_r            <= 32'sd0;
            rope_bc_r            <= 32'sd0;
            sw_y0_r              <= 16'sd0;
            sw_y1_r              <= 16'sd0;
            sw_h3_r              <= 16'sd0;
            sw8_h3_r             <= 8'sd0;
            sw_idx_r             <= 8'd0;
            sw_frac_r            <= 8'd0;
            sw_silu_r            <= 18'sd0;
            sw_prod_r            <= 34'sd0;
            sw_shift_out_r       <= 5'd0;
            sw16_half32_r        <= 32'sd0;
            sw16_out8_r          <= 8'd0;
            res_half_r           <= 64'sd0;
            res_x64_r            <= 64'sd0;
            res_d_shifted_r      <= 64'sd0;
            wr_mode_i32_r        <= 1'b0;
            wr_beat_addr_r       <= {ACT_AW{1'b0}};
            wr_beat_buf_r        <= 128'd0;
            wr_strb_buf_r        <= 16'd0;
            rq_drain_seen_last_r <= 1'b0;
            sram_rd_wait_r       <= 1'b0;
            err_r                <= 1'b0;
            val_r                <= 30'd0;
        end else begin
            // Default 1-cycle strobes
            done_o         <= 1'b0;
            sqrt_start_o   <= 1'b0;
            div_start_o    <= 1'b0;
            rq_valid_o     <= 1'b0;
            sram_wr_en_o   <= 1'b0;
            sram_rd_en_o   <= 1'b0;

            // Sticky AXI read error tracking
            if (rd_err_i && (state != S_IDLE) && (state != S_FINISH)) begin
                err_r <= 1'b1;
                if (tbl_is_lut) begin
                    cache_valid_r <= 1'b0;
                end
            end

            // Concurrent requant_pipe output sink
            if (rq_valid_i) begin
                if (op_r == OP_SWIGLU16DYN) begin
                    if (abs32(rq_out_i) > max_abs_r) begin
                        max_abs_r <= abs32(rq_out_i);
                    end
                end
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
                if (rq_meta_i[4]) begin
                    rq_drain_seen_last_r <= 1'b1;
                end
            end

            case (state)
                // ------------------------------------------------------------
                S_IDLE: begin
                    if (start_i) begin
                        op_r                 <= cfg_op_i;
                        act0_base_r          <= cfg_act0_i[ACT_AW+3:4];
                        act1_base_r          <= cfg_act1_i[ACT_AW+3:4];
                        act2_base_r          <= cfg_act2_i[ACT_AW+3:4];
                        tmp_base_r           <= cfg_tmp_act_i[ACT_AW+3:4];
                        size_r               <= cfg_size_i;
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
                        err_r                <= 1'b0;
                        val_r                <= 30'd0;
                        tbl_is_rope          <= 1'b0;
                        tbl_is_lut           <= 1'b0;

                        case (cfg_op_i)
                            OP_RMSNORM: begin
                                wr_mode_i32_r  <= 1'b0;
                                wr_beat_addr_r <= cfg_act1_i[ACT_AW+3:4];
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
                                wr_mode_i32_r  <= 1'b0;
                                wr_beat_addr_r <= cfg_act2_i[ACT_AW+3:4];
                                if (lut_cache_hit) begin
                                    state <= S_SW8_RD_H1;
                                end else begin
                                    tbl_is_lut          <= 1'b1;
                                    tbl_wr_idx          <= 9'd0;
                                    tbl_beats_rem       <= 6'd32;
                                    cache_valid_r       <= 1'b0;
                                    rd_cmd_valid_o      <= 1'b1;
                                    rd_cmd_addr_o       <= cfg_ddr_addr_i;
                                    rd_cmd_row_beats_o  <= 24'd32;
                                    rd_cmd_row_stride_o <= 32'd0;
                                    rd_cmd_num_rows_o   <= 16'd1;
                                    dma_next_state      <= S_TBL_RECV;
                                    state               <= S_DMA_CMD;
                                end
                            end

                            OP_SWIGLU16DYN: begin
                                wr_mode_i32_r  <= 1'b1;
                                wr_beat_addr_r <= cfg_tmp_act_i[ACT_AW+3:4];
                                if (lut_cache_hit) begin
                                    state <= S_SW16_P1_RD_H1;
                                end else begin
                                    tbl_is_lut          <= 1'b1;
                                    tbl_wr_idx          <= 9'd0;
                                    tbl_beats_rem       <= 6'd33;
                                    cache_valid_r       <= 1'b0;
                                    rd_cmd_valid_o      <= 1'b1;
                                    rd_cmd_addr_o       <= cfg_ddr_addr_i;
                                    rd_cmd_row_beats_o  <= 24'd33;
                                    rd_cmd_row_stride_o <= 32'd0;
                                    rd_cmd_num_rows_o   <= 16'd1;
                                    dma_next_state      <= S_TBL_RECV;
                                    state               <= S_DMA_CMD;
                                end
                            end

                            OP_RES_ADD32: begin
                                wr_mode_i32_r  <= 1'b1;
                                wr_beat_addr_r <= cfg_act0_i[ACT_AW+3:4];
                                res_half_r     <= (cfg_eps_or_shift_i > 32'sd0) ?
                                                  (64'sd1 <<< (cfg_eps_or_shift_i[4:0] - 5'd1)) : 64'sd0;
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
                    if (!rd_busy_i && !rd_out_valid_i) begin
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
                        lut_mem[tbl_wr_idx] <= $signed(dma_beat_r[16*unpack_cnt +: 16]);
                    end
                    tbl_wr_idx <= tbl_wr_idx + 9'd1;
                    if (unpack_cnt == 3'd7) begin
                        if (tbl_beats_rem == 6'd1) begin
                            tbl_beats_rem <= 6'd0;
                            if (err_r || rd_err_i) begin
                                cache_valid_r <= tbl_is_lut ? 1'b0 : cache_valid_r;
                                tbl_is_lut    <= 1'b0;
                                tbl_is_rope   <= 1'b0;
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
                // op 0: VEC_RMSNORM
                // ------------------------------------------------------------
                S_NRM_MAX_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_NRM_MAX_WAIT;
                end

                S_NRM_MAX_WAIT: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= S_NRM_MAX_PROC;
                    end
                end

                S_NRM_MAX_PROC: begin
                    if (abs32(cur_a_i32) > max_abs_r) begin
                        max_abs_r <= abs32(cur_a_i32);
                    end
                    if (is_last_elem) begin
                        idx_r <= 13'd0;
                        state <= S_NRM_SHIFT;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_NRM_MAX_RD;
                        end
                    end
                end

                S_NRM_SHIFT: begin
                    nrm_shift_r <= nrm_sh_calc;
                    idx_r       <= 13'd0;
                    state       <= S_NRM_SS_RD;
                end

                S_NRM_SS_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + (flag_r ? idx_beat_i32 : idx_beat_i16);
                    state          <= S_NRM_SS_WAIT;
                end

                S_NRM_SS_WAIT: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= S_NRM_SS_PROC;
                    end
                end

                S_NRM_SS_PROC: begin
                    if (flag_r) begin
                        xi_s_r <= (nrm_shift_r > 5'd0) ? $signed(cur_a_i32 >>> nrm_shift_r) : cur_a_i32[16:0];
                    end else begin
                        xi_s_r <= {cur_a_i16[15], cur_a_i16};
                    end
                    state <= S_NRM_SS_MUL;
                end

                S_NRM_SS_MUL: begin
                    xi_sq_r <= $signed(xi_s_r) * $signed(xi_s_r);
                    state   <= S_NRM_SS_ACC;
                end

                S_NRM_SS_ACC: begin
                    ss_r <= ss_r + {30'd0, xi_sq_r};
                    if (is_last_elem) begin
                        idx_r       <= 13'd0;
                        div_start_o <= 1'b1;
                        div_num_o   <= (ss_r + {30'd0, xi_sq_r}) << 16;
                        div_den_o   <= {19'd0, size_r};
                        state       <= S_NRM_WAIT_MEAN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (flag_r ? (idx_r[1:0] == 2'd3) : (idx_r[2:0] == 3'd7)) begin
                            state <= S_NRM_SS_RD;
                        end else begin
                            state <= S_NRM_SS_PROC;
                        end
                    end
                end

                S_NRM_WAIT_MEAN: begin
                    if (div_done_i) begin
                        sqrt_start_o <= 1'b1;
                        sqrt_x_o     <= div_q_i + nrm_eps_term;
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
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= idx_r[0] ? S_NRM_OUT_SEL : S_NRM_OUT_DMA;
                    end
                end

                S_NRM_OUT_DMA: begin
                    if (rd_out_valid_i) begin
                        dma_beat_r <= rd_out_data_i;
                        state      <= S_NRM_OUT_SEL;
                    end
                end

                S_NRM_OUT_SEL: begin
                    if (flag_r) begin
                        xi_s_r <= (nrm_shift_r > 5'd0) ? $signed(cur_a_i32 >>> nrm_shift_r) : cur_a_i32[16:0];
                    end else begin
                        xi_s_r <= {cur_a_i16[15], cur_a_i16};
                    end
                    nrm_rq_m_r <= idx_r[0] ? $signed(dma_beat_r[95:64])  : $signed(dma_beat_r[31:0]);
                    nrm_rq_s_r <= idx_r[0] ? dma_beat_r[127:96]          : dma_beat_r[63:32];
                    state      <= S_NRM_OUT_MUL1;
                end

                S_NRM_OUT_MUL1: begin
                    p_hi_r  <= $signed(xi_s_r) * $signed({1'b0, inv_r[46:32]});
                    p_mid_r <= $signed(xi_s_r) * $signed({1'b0, inv_r[31:16]});
                    p_lo_r  <= $signed(xi_s_r) * $signed({1'b0, inv_r[15:0]});
                    state   <= S_NRM_OUT_MUL2;
                end

                S_NRM_OUT_MUL2: begin
                    nrm_prod_r <= nrm_p_hi_ext + nrm_p_mid_ext + nrm_p_lo_ext;
                    state      <= S_NRM_OUT_PUSH;
                end

                S_NRM_OUT_PUSH: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= nrm_t64[31:0];
                    rq_m_o     <= nrm_rq_m_r;
                    rq_s_o     <= nrm_rq_s_r;
                    rq_meta_o  <= {is_last_elem, idx_r[3:0]};
                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (flag_r ? (idx_r[1:0] == 2'd3) : (idx_r[2:0] == 3'd7)) begin
                            state <= S_NRM_OUT_RD;
                        end else if (idx_r[0]) begin
                            // Next element is even -> need next norm_rq DMA beat
                            state <= S_NRM_OUT_DMA;
                        end else begin
                            // Next element is odd -> reuse dma_beat_r & beat_a_r
                            state <= S_NRM_OUT_SEL;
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
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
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
                // op 2: VEC_SWIGLU8
                // ------------------------------------------------------------
                S_SW8_RD_H1: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i8;
                    state          <= S_SW8_WAIT_H1;
                end

                S_SW8_WAIT_H1: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= S_SW8_RD_H3;
                    end
                end

                S_SW8_RD_H3: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i8;
                    state          <= S_SW8_WAIT_H3;
                end

                S_SW8_WAIT_H3: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_b_r       <= sram_rd_data_i;
                        state          <= S_SW8_LUT;
                    end
                end

                S_SW8_LUT: begin
                    sw_y0_r  <= lut_mem[{1'b0, sw8_idx_s[7:0]}];
                    sw8_h3_r <= cur_b_i8;
                    state    <= S_SW8_MUL;
                end

                S_SW8_MUL: begin
                    sw_prod_r <= $signed(sw_y0_r) * $signed(sw8_h3_r);
                    state     <= S_SW8_PUSH;
                end

                S_SW8_PUSH: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= sw_prod_r[31:0];
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {is_last_elem, idx_r[3:0]};
                    if (is_last_elem) begin
                        state <= S_WAIT_RQ_DRAIN;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[3:0] == 4'd15) begin
                            state <= S_SW8_RD_H1;
                        end else begin
                            state <= S_SW8_LUT;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 3: VEC_SWIGLU16_DYN
                // ------------------------------------------------------------
                S_SW16_P1_RD_H1: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i16;
                    state          <= S_SW16_P1_WAIT_H1;
                end

                S_SW16_P1_WAIT_H1: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= S_SW16_P1_RD_H3;
                    end
                end

                S_SW16_P1_RD_H3: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i16;
                    state          <= S_SW16_P1_WAIT_H3;
                end

                S_SW16_P1_WAIT_H3: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_b_r       <= sram_rd_data_i;
                        state          <= S_SW16_P1_PREP;
                    end
                end

                S_SW16_P1_PREP: begin
                    sw_idx_r  <= sw_u17[15:8];
                    sw_frac_r <= sw_u17[7:0];
                    sw_h3_r   <= cur_b_i16;
                    state     <= S_SW16_P1_LUT0;
                end

                S_SW16_P1_LUT0: begin
                    sw_y0_r <= lut_mem[{1'b0, sw_idx_r}];
                    state   <= S_SW16_P1_LUT1;
                end

                S_SW16_P1_LUT1: begin
                    sw_y1_r <= lut_mem[{1'b0, sw_idx_r} + 9'd1];
                    state   <= S_SW16_P1_INTERP;
                end

                S_SW16_P1_INTERP: begin
                    sw_silu_r <= sw_silu_val;
                    state     <= S_SW16_P1_MUL;
                end

                S_SW16_P1_MUL: begin
                    sw_prod_r <= $signed(sw_silu_r) * $signed(sw_h3_r);
                    state     <= S_SW16_P1_PUSH;
                end

                S_SW16_P1_PUSH: begin
                    rq_valid_o <= 1'b1;
                    rq_x_o     <= sw_prod_r[31:0];
                    rq_m_o     <= rq_m_r;
                    rq_s_o     <= rq_s_r;
                    rq_meta_o  <= {is_last_elem, 2'b00, idx_r[1:0]};
                    if (is_last_elem) begin
                        state <= S_SW16_DRAIN_P1;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[2:0] == 3'd7) begin
                            state <= S_SW16_P1_RD_H1;
                        end else begin
                            state <= S_SW16_P1_PREP;
                        end
                    end
                end

                S_SW16_DRAIN_P1: begin
                    if (rq_drain_seen_last_r) begin
                        rq_drain_seen_last_r <= 1'b0;
                        state                <= S_SW16_CALC_SH;
                    end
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
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= S_SW16_P2_RND;
                    end
                end

                S_SW16_P2_RND: begin
                    sw16_out8_r <= sw16_out8;
                    state       <= S_SW16_P2_PROC;
                end

                S_SW16_P2_PROC: begin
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

                    if (is_last_elem) begin
                        state <= S_FINISH;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_SW16_P2_RD;
                        end else begin
                            state <= S_SW16_P2_RND;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 4: VEC_RES_ADD32 (in-place x32 += shifted delta)
                // ------------------------------------------------------------
                S_RES_RD_X: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_RES_WAIT_X;
                end

                S_RES_WAIT_X: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
                        state          <= flag_r ? S_RES_DMA_D : S_RES_RD_D;
                    end
                end

                S_RES_RD_D: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act1_base_r + idx_beat_i32;
                    state          <= S_RES_WAIT_D;
                end

                S_RES_WAIT_D: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_b_r       <= sram_rd_data_i;
                        state          <= S_RES_SHIFT;
                    end
                end

                S_RES_DMA_D: begin
                    if (rd_out_valid_i) begin
                        beat_b_r <= rd_out_data_i;
                        state    <= S_RES_SHIFT;
                    end
                end

                S_RES_SHIFT: begin
                    res_x64_r       <= res_x64;
                    res_d_shifted_r <= res_d_shifted;
                    state           <= S_RES_PROC;
                end

                S_RES_PROC: begin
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

                    if (is_last_elem) begin
                        state <= flag_r ? S_DMA_DRAIN : S_FINISH;
                    end else begin
                        idx_r <= idx_r + 13'd1;
                        if (idx_r[1:0] == 2'd3) begin
                            state <= S_RES_RD_X;
                        end else begin
                            state <= S_RES_SHIFT;
                        end
                    end
                end

                // ------------------------------------------------------------
                // op 5: VEC_REQUANT (int32 -> int8)
                // ------------------------------------------------------------
                S_RQ_RD: begin
                    sram_rd_en_o   <= 1'b1;
                    sram_rd_addr_o <= act0_base_r + idx_beat_i32;
                    state          <= S_RQ_WAIT;
                end

                S_RQ_WAIT: begin
                    if (!sram_rd_wait_r) begin
                        sram_rd_wait_r <= 1'b1;
                    end else begin
                        sram_rd_wait_r <= 1'b0;
                        beat_a_r       <= sram_rd_data_i;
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
                // Shared requant_pipe drain + DMA quiesce
                // ------------------------------------------------------------
                S_WAIT_RQ_DRAIN: begin
                    if (rq_drain_seen_last_r) begin
                        if (op_r == OP_RMSNORM) begin
                            state <= S_DMA_DRAIN;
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
