`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & 3-stage registered command validation for Elementwise / LUT VPU
// (funct3 = 5, NPU v8).
//
// Supported ops:
//   op 0: VEC_RMSNORM      (int16 v4 / int32 v5 HDR -> int8, batched nvec=1..8)
//   op 1: VEC_ROPE         (int16 -> int8, batched nvec=1..8 w/ cos_sin stride)
//   op 2: VEC_SWIGLU8      (int8 x int8 w/ LUT256 -> int8, batched nvec=1..8)
//   op 3: VEC_SWIGLU16_DYN (int16 x int16 w/ LUT257 PWL -> int8 + hpShiftK, batched nvec=1..8)
//   op 4: VEC_RES_ADD32    (in-place int32 += shifted int32 from SRAM or DDR, batched nvec=1..8)
//   op 5: VEC_REQUANT      (int32 -> int8, batched nvec=1..8)
//   op 6: VEC_EMBED        (DDR int8 row -> requant -> sat16/int32 in act_sram)
//
// Batched / 128 KiB encoding (100% backward compatible when rs1==0 && rs2==0):
//   rs1_i[15:0]  = stride0 (16B-aligned byte stride for act0)
//   rs1_i[31:16] = stride1 (16B-aligned byte stride for act1)
//   rs2_i[3:0]   = nvec_m1 (0..7 -> 1..8 vectors; >=8 -> STATUS_BAD)
//   rs2_i[7:4]   = {tmp_act_hi, act2_hi, act1_hi, act0_hi} (128 KiB bank bits)
//   rs2_i[23:8]  = stride2 (16B-aligned stride for act2 or cos_sin/delta DDR)
//////////////////////////////////////////////////////////////////////////////////

module vec_ctrl #(
    parameter integer ACT_AW = 13
) (
    input  wire        clk,
    input  wire        rst_n,

    // Dispatch interface
    input  wire        start_i,
    input  wire [5:0]  op_i,
    input  wire [31:0] rs1_i,
    input  wire [31:0] rs2_i,
    input  wire [63:0] arg0_i,
    input  wire [63:0] arg1_i,
    input  wire [63:0] arg2_i,
    output reg  [31:0] vec_shifts_o,
    output reg  [7:0]  vec_shift_dirs_o,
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
    output reg  [16:0] cfg_act0_o,       // x / in / h1 / x32 / in32 / embed_out
    output reg  [16:0] cfg_act1_o,       // out (norm/rope/requant) / h3 (swiglu) / delta (res_add32)
    output reg  [16:0] cfg_act2_o,       // out (swiglu8/16)
    output reg  [16:0] cfg_tmp_act_o,    // tmp_act (swiglu16_dyn)
    output reg  [12:0] cfg_size_o,       // size or dim (1..4096)
    output reg  [7:0]  cfg_head_size_o,  // headSize (2..128)
    output reg         cfg_flag_o,       // is_int32 (norm/embed) / delta_from_ddr (res_add32)
    output reg  [31:0] cfg_ddr_addr_o,   // norm_rq / cos_sin / lut / delta_ddr / row_ddr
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
    localparam [5:0] OP_EMBED       = 6'd6;

    localparam [31:0] STATUS_OK  = 32'd0;
    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR = {2'd2, 30'd0};

    localparam integer ACT_BYTES = (1 << (ACT_AW + 4)); // 131072

    localparam [2:0] ST_IDLE      = 3'd0;
    localparam [2:0] ST_CHECK1    = 3'd1;
    localparam [2:0] ST_CHECK2    = 3'd2;
    localparam [2:0] ST_CHECK3    = 3'd3;
    localparam [2:0] ST_CHECK_MOD = 3'd4;
    localparam [2:0] ST_RUN       = 3'd5;
    localparam [2:0] ST_NEXT_VEC  = 3'd6;

    reg [2:0]  state;

    // Input register stage (breaks u_regfile/u_fifo -> validation critical path)
    reg [5:0]  op_r;
    reg [31:0] rs1_r;
    reg [31:0] rs2_r;
    reg [63:0] arg0_r;
    reg [63:0] arg1_r;
    reg [63:0] arg2_r;

    // Field extraction (17-bit act_sram addresses via rs2_r[7:4])
    wire [16:0] f_a0      = {rs2_r[4], arg0_r[15:0]};
    wire [16:0] f_a1      = {rs2_r[5], arg0_r[31:16]};
    wire [16:0] f_a2      = {rs2_r[6], arg0_r[47:32]};
    wire [15:0] f_a3      = arg0_r[63:48];
    wire        f_flag    = arg0_r[48];
    wire [31:0] f_ddr     = arg1_r[31:0];
    wire [16:0] f_tmp_act = {rs2_r[7], arg1_r[47:32]};
    wire signed [31:0] f_arg1_hi = $signed(arg1_r[63:32]);
    wire signed [31:0] f_rq_m    = $signed(arg2_r[31:0]);
    wire [31:0]        f_rq_s    = arg2_r[63:32];

    wire [15:0] f_stride0 = rs1_r[15:0];
    wire [15:0] f_stride1 = rs1_r[31:16];
    wire [3:0]  f_nvec_m1 = rs2_r[3:0];
    wire [15:0] f_stride2 = rs2_r[23:8];

    // Batched loop state
    reg [2:0]  vec_idx_r;
    reg [2:0]  nvec_m1_r;
    reg [15:0] stride0_r;
    reg [15:0] stride1_r;
    reg [15:0] stride2_r;

    // Stage 1 precomputed byte lengths & last-vector base offsets (registered before ST_CHECK2)
    reg [15:0] len_sz1_r;
    reg [15:0] len_sz2_r;
    reg [15:0] len_sz4_r;
    reg [15:0] len_sz4_al16_r;
    reg [15:0] len_dim_r;
    reg [15:0] len_dim2_r;
    reg [19:0] a0_last_r;
    reg [19:0] a1_last_r;
    reg [19:0] a2_last_r;
    reg        sz1_ok_r;
    reg        emb_sz_ok_r;
    reg        dim_ok_r;
    reg        hs_ok_r;
    reg        shiftk_ok_r;
    reg        nvec_ok_r;
    reg        st0_ok_r, st1_ok_r, st2_ok_r;
    reg        a0_al_r, a1_al_r, a2_al_r, tmp_al_r, ddr_al_r;

    wire [20:0] end_a0_sz1   = {1'b0, a0_last_r} + {5'd0, len_sz1_r};
    wire [20:0] end_a0_sz2   = {1'b0, a0_last_r} + {5'd0, len_sz2_r};
    wire [20:0] end_a0_sz4   = {1'b0, a0_last_r} + {5'd0, len_sz4_r};
    wire [20:0] end_a1_sz1   = {1'b0, a1_last_r} + {5'd0, len_sz1_r};
    wire [20:0] end_a1_sz2   = {1'b0, a1_last_r} + {5'd0, len_sz2_r};
    wire [20:0] end_a1_sz4   = {1'b0, a1_last_r} + {5'd0, len_sz4_r};
    wire [20:0] end_a2_sz1   = {1'b0, a2_last_r} + {5'd0, len_sz1_r};
    wire [20:0] end_a0_dim2  = {1'b0, a0_last_r} + {5'd0, len_dim2_r};
    wire [20:0] end_a1_dim1  = {1'b0, a1_last_r} + {5'd0, len_dim_r};
    wire [20:0] end_a0_nrm   = f_flag ? end_a0_sz4 : end_a0_sz2;
    wire [17:0] end_tmp_al16 = {1'b0, f_tmp_act} + {2'd0, len_sz4_al16_r};

    wire [20:0] act_lim      = ACT_BYTES[20:0];
    wire [17:0] act_lim_tmp  = ACT_BYTES[17:0];

    wire ok_rmsnorm = (op_r == OP_RMSNORM) && nvec_ok_r && sz1_ok_r &&
                      a0_al_r && a1_al_r && ddr_al_r && st0_ok_r && st1_ok_r &&
                      (end_a0_nrm <= act_lim) && (end_a1_sz1 <= act_lim);

    wire ok_rope_pre = (op_r == OP_ROPE) && nvec_ok_r && dim_ok_r && hs_ok_r &&
                       !f_a2[0] && !f_a3[0] && (f_a2[15:0] >= f_a3) &&
                       a0_al_r && a1_al_r && ddr_al_r && st0_ok_r && st1_ok_r && st2_ok_r &&
                       (end_a0_dim2 <= act_lim) && (end_a1_dim1 <= act_lim);

    wire ok_swiglu8 = (op_r == OP_SWIGLU8) && nvec_ok_r &&
                      (f_a3 >= 16'd1 && f_a3 <= 16'd4096) &&
                      a0_al_r && a1_al_r && a2_al_r && ddr_al_r && st0_ok_r && st1_ok_r && st2_ok_r &&
                      (end_a0_sz1 <= act_lim) && (end_a1_sz1 <= act_lim) && (end_a2_sz1 <= act_lim);

    wire ok_swiglu16 = (op_r == OP_SWIGLU16DYN) && nvec_ok_r &&
                       (f_a3 >= 16'd1 && f_a3 <= 16'd4096) &&
                       a0_al_r && a1_al_r && a2_al_r && tmp_al_r && ddr_al_r &&
                       st0_ok_r && st1_ok_r && st2_ok_r &&
                       (end_a0_sz2 <= act_lim) && (end_a1_sz2 <= act_lim) &&
                       (end_a2_sz1 <= act_lim) && (end_tmp_al16 <= act_lim_tmp);

    wire ok_res_add32 = (op_r == OP_RES_ADD32) && nvec_ok_r && sz1_ok_r && shiftk_ok_r &&
                        a0_al_r && st0_ok_r && (end_a0_sz4 <= act_lim) &&
                        (f_flag ? (ddr_al_r && st2_ok_r) : (a1_al_r && st1_ok_r && (end_a1_sz4 <= act_lim)));

    wire ok_requant = (op_r == OP_REQUANT) && nvec_ok_r && sz1_ok_r &&
                      a0_al_r && a1_al_r && st0_ok_r && st1_ok_r &&
                      (end_a0_sz4 <= act_lim) && (end_a1_sz1 <= act_lim);

    wire ok_embed = (op_r == OP_EMBED) && (f_nvec_m1 == 4'd0) && emb_sz_ok_r &&
                    a0_al_r && ddr_al_r && (end_a0_nrm <= act_lim);

    reg        ok_rmsnorm_r;
    reg        ok_rope_pre_r;
    reg        ok_swiglu8_r;
    reg        ok_swiglu16_r;
    reg        ok_res_add32_r;
    reg        ok_requant_r;
    reg        ok_embed_r;

    wire [15:0] sz_for_len = (op_r == OP_EMBED) ? f_a1[15:0] :
                             (op_r == OP_SWIGLU8 || op_r == OP_SWIGLU16DYN) ? f_a3 : f_a2[15:0];

    // Sign-magnitude conversion for VEC_SWIGLU16_DYN hpShiftK in [-12, +12]
    wire signed [5:0] sw_k_s   = $signed(dp_val_i[5:0]);
    wire [3:0]        sw_mag_w = sw_k_s[5] ? (4'd0 - sw_k_s[3:0]) : sw_k_s[3:0];
    wire              sw_dir_w = (!sw_k_s[5]) && (sw_k_s != 6'd0);

    always @(posedge clk) begin
        if (!rst_n) begin
            state              <= ST_IDLE;
            op_r               <= 6'd0;
            rs1_r              <= 32'd0;
            rs2_r              <= 32'd0;
            arg0_r             <= 64'd0;
            arg1_r             <= 64'd0;
            arg2_r             <= 64'd0;
            vec_shifts_o       <= 32'd0;
            vec_shift_dirs_o   <= 8'd0;
            vec_idx_r          <= 3'd0;
            nvec_m1_r          <= 3'd0;
            stride0_r          <= 16'd0;
            stride1_r          <= 16'd0;
            stride2_r          <= 16'd0;
            len_sz1_r          <= 16'd0;
            len_sz2_r          <= 16'd0;
            len_sz4_r          <= 16'd0;
            len_sz4_al16_r     <= 16'd0;
            len_dim_r          <= 16'd0;
            len_dim2_r         <= 16'd0;
            a0_last_r          <= 20'd0;
            a1_last_r          <= 20'd0;
            a2_last_r          <= 20'd0;
            sz1_ok_r           <= 1'b0;
            emb_sz_ok_r        <= 1'b0;
            dim_ok_r           <= 1'b0;
            hs_ok_r            <= 1'b0;
            shiftk_ok_r        <= 1'b0;
            nvec_ok_r          <= 1'b0;
            st0_ok_r           <= 1'b0;
            st1_ok_r           <= 1'b0;
            st2_ok_r           <= 1'b0;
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
            ok_embed_r         <= 1'b0;
            done_o             <= 1'b0;
            result_o           <= 32'd0;
            chk_div_start_o    <= 1'b0;
            chk_div_num_o      <= 64'd0;
            chk_div_den_o      <= 32'd0;
            dp_start_o         <= 1'b0;
            cfg_op_o           <= 3'd0;
            cfg_act0_o         <= 17'd0;
            cfg_act1_o         <= 17'd0;
            cfg_act2_o         <= 17'd0;
            cfg_tmp_act_o      <= 17'd0;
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
                        rs1_r  <= rs1_i;
                        rs2_r  <= rs2_i;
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
                    len_dim_r      <= f_a2[15:0];
                    len_dim2_r     <= {f_a2[14:0], 1'b0};
                    a0_last_r      <= {3'd0, f_a0} + (f_nvec_m1[2:0] * f_stride0);
                    a1_last_r      <= {3'd0, f_a1} + (f_nvec_m1[2:0] * f_stride1);
                    a2_last_r      <= {3'd0, f_a2} + (f_nvec_m1[2:0] * f_stride2);

                    sz1_ok_r    <= (f_a2[15:0] >= 16'd1 && f_a2[15:0] <= 16'd4096);
                    emb_sz_ok_r <= (f_a1[15:0] >= 16'd1 && f_a1[15:0] <= 16'd4096);
                    dim_ok_r    <= (f_a2[15:0] >= 16'd2 && f_a2[15:0] <= 16'd4096);
                    hs_ok_r     <= (f_a3 >= 16'd2 && f_a3 <= 16'd128);
                    shiftk_ok_r <= (f_arg1_hi >= -32'sd16) && (f_arg1_hi <= 32'sd24);
                    nvec_ok_r   <= (f_nvec_m1 < 4'd8);
                    st0_ok_r    <= (f_nvec_m1 == 4'd0) || (f_stride0[3:0] == 4'd0);
                    st1_ok_r    <= (f_nvec_m1 == 4'd0) || (f_stride1[3:0] == 4'd0);
                    st2_ok_r    <= (f_nvec_m1 == 4'd0) || (f_stride2[3:0] == 4'd0);

                    a0_al_r  <= (f_a0[3:0] == 4'd0);
                    a1_al_r  <= (f_a1[3:0] == 4'd0);
                    a2_al_r  <= (f_a2[3:0] == 4'd0);
                    tmp_al_r <= (f_tmp_act[3:0] == 4'd0);
                    ddr_al_r <= (f_ddr[3:0] == 4'd0);

                    // Pre-latch static configuration (zero CE fanout from ok_* checks)
                    vec_idx_r          <= 3'd0;
                    nvec_m1_r          <= f_nvec_m1[2:0];
                    stride0_r          <= f_stride0;
                    stride1_r          <= f_stride1;
                    stride2_r          <= f_stride2;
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
                    ok_embed_r     <= ok_embed;
                    state          <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    if (ok_rmsnorm_r || ok_swiglu8_r || ok_swiglu16_r || ok_res_add32_r || ok_requant_r || ok_embed_r) begin
                        if (ok_swiglu16_r) begin
                            vec_shifts_o     <= 32'd0;
                            vec_shift_dirs_o <= 8'd0;
                        end
                        dp_start_o <= 1'b1;
                        state      <= ST_RUN;
                    end else if (ok_rope_pre_r) begin
                        chk_div_start_o <= 1'b1;
                        chk_div_num_o   <= {48'd0, f_a2[15:0]};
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
                        if (dp_err_i) begin
                            done_o   <= 1'b1;
                            result_o <= STATUS_ERR;
                            state    <= ST_IDLE;
                        end else begin
                            if (op_r == OP_SWIGLU16DYN) begin
                                vec_shifts_o[4*vec_idx_r +: 4] <= sw_mag_w;
                                vec_shift_dirs_o[vec_idx_r]    <= sw_dir_w;
                            end
                            if (vec_idx_r == nvec_m1_r) begin
                                done_o   <= 1'b1;
                                result_o <= (op_r == OP_SWIGLU16DYN && nvec_m1_r != 3'd0) ? STATUS_OK : {2'd0, dp_val_i};
                                state    <= ST_IDLE;
                            end else begin
                                vec_idx_r  <= vec_idx_r + 3'd1;
                                cfg_act0_o <= cfg_act0_o + {1'b0, stride0_r};
                                cfg_act1_o <= cfg_act1_o + {1'b0, stride1_r};
                                if ((op_r == OP_ROPE) || (op_r == OP_RES_ADD32 && cfg_flag_o)) begin
                                    cfg_ddr_addr_o <= cfg_ddr_addr_o + {16'd0, stride2_r};
                                end else begin
                                    cfg_act2_o <= cfg_act2_o + {1'b0, stride2_r};
                                end
                                state <= ST_NEXT_VEC;
                            end
                        end
                    end
                end

                ST_NEXT_VEC: begin
                    dp_start_o <= 1'b1;
                    state      <= ST_RUN;
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
