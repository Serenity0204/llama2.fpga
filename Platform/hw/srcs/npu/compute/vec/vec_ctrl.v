`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & 2-stage registered command validation for Elementwise / LUT VPU
// (funct3 = 5, NPU v6 Phase 3).
//
// Supported ops:
//   op 0: VEC_RMSNORM      (int16 v4 / int32 v5 HDR -> int8)
//   op 1: VEC_ROPE         (int16 -> int8)
//   op 2: VEC_SWIGLU8      (int8 x int8 w/ LUT256 -> int8)
//   op 3: VEC_SWIGLU16_DYN (int16 x int16 w/ LUT257 PWL -> int8 + hpShiftK)
//   op 4: VEC_RES_ADD32    (in-place int32 += shifted int32 from SRAM or DDR)
//   op 5: VEC_REQUANT      (int32 -> int8)
//
// Mirrors attn_ctrl.v's ST_CHECK1 / ST_CHECK2 pipeline for clean 81.25 MHz closure.
//////////////////////////////////////////////////////////////////////////////////

module vec_ctrl #(
    parameter integer ACT_AW = 12
) (
    input  wire        clk,
    input  wire        rst_n,

    // Dispatch interface
    input  wire        start_i,
    input  wire [5:0]  op_i,
    input  wire [63:0] arg0_i,
    input  wire [63:0] arg1_i,
    input  wire [63:0] arg2_i,
    output reg         done_o,
    output reg  [31:0] result_o,

    // Shared divider hook for VEC_ROPE (dim % headSize == 0) check
    output reg         chk_div_start_o,
    output reg  [63:0] chk_div_num_o,
    output reg  [31:0] chk_div_den_o,
    input  wire        chk_div_done_i,
    input  wire [31:0] chk_div_rem_i,

    // Latched config for vec_dp
    output reg         dp_start_o,
    output reg  [2:0]  cfg_op_o,
    output reg  [15:0] cfg_act0_o,       // x / in / h1 / x32 / in32
    output reg  [15:0] cfg_act1_o,       // out (norm/rope/requant) / h3 (swiglu) / delta (res_add32)
    output reg  [15:0] cfg_act2_o,       // out (swiglu8/16)
    output reg  [15:0] cfg_tmp_act_o,    // tmp_act (swiglu16_dyn)
    output reg  [12:0] cfg_size_o,       // size or dim (1..4096)
    output reg  [7:0]  cfg_head_size_o,  // headSize (2..128)
    output reg         cfg_flag_o,       // is_int32 (norm) / delta_from_ddr (res_add32)
    output reg  [31:0] cfg_ddr_addr_o,   // norm_rq / cos_sin / lut / delta_ddr
    output reg  signed [31:0] cfg_eps_or_shift_o, // eps (norm) / shiftK (res_add32)
    output reg  signed [31:0] cfg_rq_m_o,
    output reg  [31:0]        cfg_rq_s_o,

    input  wire        dp_done_i,
    input  wire        dp_err_i,
    input  wire [29:0] dp_val_i
);

    localparam [5:0] OP_RMSNORM     = 6'd0;
    localparam [5:0] OP_ROPE        = 6'd1;
    localparam [5:0] OP_SWIGLU8     = 6'd2;
    localparam [5:0] OP_SWIGLU16DYN = 6'd3;
    localparam [5:0] OP_RES_ADD32   = 6'd4;
    localparam [5:0] OP_REQUANT     = 6'd5;

    localparam [31:0] STATUS_OK  = 32'd0;
    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR = {2'd2, 30'd0};

    localparam integer ACT_BYTES = (1 << (ACT_AW + 4)); // 65536

    localparam [2:0] ST_IDLE      = 3'd0;
    localparam [2:0] ST_CHECK1    = 3'd1;
    localparam [2:0] ST_CHECK2    = 3'd2;
    localparam [2:0] ST_CHECK3    = 3'd3;
    localparam [2:0] ST_CHECK_MOD = 3'd4;
    localparam [2:0] ST_RUN       = 3'd5;

    reg [2:0]  state;

    // Input register stage (breaks u_regfile/u_fifo -> validation critical path)
    reg [5:0]  op_r;
    reg [63:0] arg0_r;
    reg [63:0] arg1_r;
    reg [63:0] arg2_r;

    // Field extraction
    wire [15:0] f_a0      = arg0_r[15:0];
    wire [15:0] f_a1      = arg0_r[31:16];
    wire [15:0] f_a2      = arg0_r[47:32];
    wire [15:0] f_a3      = arg0_r[63:48];
    wire        f_flag    = arg0_r[48];
    wire [31:0] f_ddr     = arg1_r[31:0];
    wire [15:0] f_tmp_act = arg1_r[47:32];
    wire signed [31:0] f_arg1_hi = $signed(arg1_r[63:32]);
    wire signed [31:0] f_rq_m    = $signed(arg2_r[31:0]);
    wire [31:0]        f_rq_s    = arg2_r[63:32];

    // Stage 1 precomputed byte lengths (registered before ST_CHECK2)
    reg [15:0] len_sz1_r;
    reg [15:0] len_sz2_r;
    reg [15:0] len_sz4_r;
    reg [15:0] len_sz4_al16_r;
    reg [15:0] len_dim_r;
    reg [15:0] len_dim2_r;
    reg        sz1_ok_r;
    reg        dim_ok_r;
    reg        hs_ok_r;
    reg        shiftk_ok_r;
    reg        a0_al_r, a1_al_r, a2_al_r, tmp_al_r, ddr_al_r;

    wire [16:0] end_a0_sz1   = {1'b0, f_a0} + {1'b0, len_sz1_r};
    wire [16:0] end_a0_sz2   = {1'b0, f_a0} + {1'b0, len_sz2_r};
    wire [16:0] end_a0_sz4   = {1'b0, f_a0} + {1'b0, len_sz4_r};
    wire [16:0] end_a1_sz1   = {1'b0, f_a1} + {1'b0, len_sz1_r};
    wire [16:0] end_a1_sz2   = {1'b0, f_a1} + {1'b0, len_sz2_r};
    wire [16:0] end_a1_sz4   = {1'b0, f_a1} + {1'b0, len_sz4_r};
    wire [16:0] end_a2_sz1   = {1'b0, f_a2} + {1'b0, len_sz1_r};
    wire [16:0] end_a2_dim1  = {1'b0, f_a2} + {1'b0, len_dim_r}; // unused, kept clear
    wire [16:0] end_a0_dim2  = {1'b0, f_a0} + {1'b0, len_dim2_r};
    wire [16:0] end_a1_dim1  = {1'b0, f_a1} + {1'b0, len_dim_r};
    wire [16:0] end_a0_nrm   = f_flag ? end_a0_sz4 : end_a0_sz2;
    wire [16:0] end_tmp_al16 = {1'b0, f_tmp_act} + {1'b0, len_sz4_al16_r};

    wire _unused_a2_dim1 = ^end_a2_dim1;

    wire [16:0] act_lim = ACT_BYTES[16:0];

    wire ok_rmsnorm = (op_r == OP_RMSNORM) && sz1_ok_r &&
                      a0_al_r && a1_al_r && ddr_al_r &&
                      (end_a0_nrm <= act_lim) && (end_a1_sz1 <= act_lim);

    wire ok_rope_pre = (op_r == OP_ROPE) && dim_ok_r && hs_ok_r &&
                       !f_a2[0] && !f_a3[0] && (f_a2 >= f_a3) &&
                       a0_al_r && a1_al_r && ddr_al_r &&
                       (end_a0_dim2 <= act_lim) && (end_a1_dim1 <= act_lim);

    wire ok_swiglu8 = (op_r == OP_SWIGLU8) &&
                      (f_a3 >= 16'd1 && f_a3 <= 16'd4096) &&
                      a0_al_r && a1_al_r && a2_al_r && ddr_al_r &&
                      (end_a0_sz1 <= act_lim) && (end_a1_sz1 <= act_lim) && (end_a2_sz1 <= act_lim);

    wire ok_swiglu16 = (op_r == OP_SWIGLU16DYN) &&
                       (f_a3 >= 16'd1 && f_a3 <= 16'd4096) &&
                       a0_al_r && a1_al_r && a2_al_r && tmp_al_r && ddr_al_r &&
                       (end_a0_sz2 <= act_lim) && (end_a1_sz2 <= act_lim) &&
                       (end_a2_sz1 <= act_lim) && (end_tmp_al16 <= act_lim);

    wire ok_res_add32 = (op_r == OP_RES_ADD32) && sz1_ok_r && shiftk_ok_r &&
                        a0_al_r && (end_a0_sz4 <= act_lim) &&
                        (f_flag ? ddr_al_r : (a1_al_r && (end_a1_sz4 <= act_lim)));

    wire ok_requant = (op_r == OP_REQUANT) && sz1_ok_r &&
                      a0_al_r && a1_al_r &&
                      (end_a0_sz4 <= act_lim) && (end_a1_sz1 <= act_lim);

    reg        ok_rmsnorm_r;
    reg        ok_rope_pre_r;
    reg        ok_swiglu8_r;
    reg        ok_swiglu16_r;
    reg        ok_res_add32_r;
    reg        ok_requant_r;

    wire [15:0] sz_for_len = (op_r == OP_SWIGLU8 || op_r == OP_SWIGLU16DYN) ? f_a3 : f_a2;

    always @(posedge clk) begin
        if (!rst_n) begin
            state              <= ST_IDLE;
            op_r               <= 6'd0;
            arg0_r             <= 64'd0;
            arg1_r             <= 64'd0;
            arg2_r             <= 64'd0;
            len_sz1_r          <= 16'd0;
            len_sz2_r          <= 16'd0;
            len_sz4_r          <= 16'd0;
            len_sz4_al16_r     <= 16'd0;
            len_dim_r          <= 16'd0;
            len_dim2_r         <= 16'd0;
            sz1_ok_r           <= 1'b0;
            dim_ok_r           <= 1'b0;
            hs_ok_r            <= 1'b0;
            shiftk_ok_r        <= 1'b0;
            a0_al_r            <= 1'b0;
            a1_al_r            <= 1'b0;
            a2_al_r            <= 1'b0;
            tmp_al_r           <= 1'b0;
            ddr_al_r           <= 1'b0;
            ok_rmsnorm_r       <= 1'b0;
            ok_rope_pre_r      <= 1'b0;
            ok_swiglu8_r       <= 1'b0;
            ok_swiglu16_r      <= 1'b0;
            ok_res_add32_r     <= 1'b0;
            ok_requant_r       <= 1'b0;
            done_o             <= 1'b0;
            result_o           <= 32'd0;
            chk_div_start_o    <= 1'b0;
            chk_div_num_o      <= 64'd0;
            chk_div_den_o      <= 32'd0;
            dp_start_o         <= 1'b0;
            cfg_op_o           <= 3'd0;
            cfg_act0_o         <= 16'd0;
            cfg_act1_o         <= 16'd0;
            cfg_act2_o         <= 16'd0;
            cfg_tmp_act_o      <= 16'd0;
            cfg_size_o         <= 13'd0;
            cfg_head_size_o    <= 8'd0;
            cfg_flag_o         <= 1'b0;
            cfg_ddr_addr_o     <= 32'd0;
            cfg_eps_or_shift_o <= 32'sd0;
            cfg_rq_m_o         <= 32'sd0;
            cfg_rq_s_o         <= 32'd0;
        end else begin
            done_o          <= 1'b0;
            chk_div_start_o <= 1'b0;
            dp_start_o      <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start_i) begin
                        op_r   <= op_i;
                        arg0_r <= arg0_i;
                        arg1_r <= arg1_i;
                        arg2_r <= arg2_i;
                        state  <= ST_CHECK1;
                    end
                end

                ST_CHECK1: begin
                    len_sz1_r      <= sz_for_len;
                    len_sz2_r      <= {sz_for_len[14:0], 1'b0};
                    len_sz4_r      <= {sz_for_len[13:0], 2'b00};
                    len_sz4_al16_r <= ({sz_for_len[13:0], 2'b00} + 16'd15) & 16'hFFF0;
                    len_dim_r      <= f_a2;
                    len_dim2_r     <= {f_a2[14:0], 1'b0};

                    sz1_ok_r    <= (f_a2 >= 16'd1 && f_a2 <= 16'd4096);
                    dim_ok_r    <= (f_a2 >= 16'd2 && f_a2 <= 16'd4096);
                    hs_ok_r     <= (f_a3 >= 16'd2 && f_a3 <= 16'd128);
                    shiftk_ok_r <= (f_arg1_hi >= -32'sd16) && (f_arg1_hi <= 32'sd24);

                    a0_al_r  <= (f_a0[3:0] == 4'd0);
                    a1_al_r  <= (f_a1[3:0] == 4'd0);
                    a2_al_r  <= (f_a2[3:0] == 4'd0);
                    tmp_al_r <= (f_tmp_act[3:0] == 4'd0);
                    ddr_al_r <= (f_ddr[3:0] == 4'd0);

                    // Pre-latch static configuration (zero CE fanout from ok_* checks)
                    cfg_op_o           <= op_r[2:0];
                    cfg_act0_o         <= f_a0;
                    cfg_act1_o         <= f_a1;
                    cfg_act2_o         <= f_a2;
                    cfg_tmp_act_o      <= f_tmp_act;
                    cfg_size_o         <= sz_for_len[12:0];
                    cfg_head_size_o    <= f_a3[7:0];
                    cfg_flag_o         <= f_flag;
                    cfg_ddr_addr_o     <= f_ddr;
                    cfg_eps_or_shift_o <= f_arg1_hi;
                    cfg_rq_m_o         <= f_rq_m;
                    cfg_rq_s_o         <= f_rq_s;
                    state              <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    ok_rmsnorm_r   <= ok_rmsnorm;
                    ok_rope_pre_r  <= ok_rope_pre;
                    ok_swiglu8_r   <= ok_swiglu8;
                    ok_swiglu16_r  <= ok_swiglu16;
                    ok_res_add32_r <= ok_res_add32;
                    ok_requant_r   <= ok_requant;
                    state          <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    if (ok_rmsnorm_r || ok_swiglu8_r || ok_swiglu16_r || ok_res_add32_r || ok_requant_r) begin
                        dp_start_o <= 1'b1;
                        state      <= ST_RUN;
                    end else if (ok_rope_pre_r) begin
                        chk_div_start_o <= 1'b1;
                        chk_div_num_o   <= {48'd0, f_a2};
                        chk_div_den_o   <= {16'd0, f_a3};
                        state           <= ST_CHECK_MOD;
                    end else begin
                        done_o   <= 1'b1;
                        result_o <= STATUS_BAD;
                        state    <= ST_IDLE;
                    end
                end

                ST_CHECK_MOD: begin
                    if (chk_div_done_i) begin
                        if (chk_div_rem_i == 32'd0) begin
                            dp_start_o <= 1'b1;
                            state      <= ST_RUN;
                        end else begin
                            done_o   <= 1'b1;
                            result_o <= STATUS_BAD;
                            state    <= ST_IDLE;
                        end
                    end
                end

                ST_RUN: begin
                    if (dp_done_i) begin
                        done_o   <= 1'b1;
                        result_o <= dp_err_i ? STATUS_ERR : {2'd0, dp_val_i};
                        state    <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
