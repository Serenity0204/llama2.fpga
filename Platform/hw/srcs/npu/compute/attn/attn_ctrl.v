`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & validation unit for the composable FlashAttention Engine (funct3 = 6):
//   op 0: ATTN_TILE_INIT     (load Q[0..NQ-1], cache exp_lut, zero m/l/acc, latch session)
//   op 1: ATTN_TILE_SCORE    (stream K tile <=64/16, compute score_tile & optional max)
//   op 2: ATTN_TILE_SOFTMAX  (optional 4-lane DSP rescale + P=exp(m-S) + l accumulation)
//   op 3: ATTN_TILE_VALUE    (stream V tile <=64/16, accumulate acc += P * V)
//   op 4: ATTN_TILE_FINALIZE (inv_l divider + 4-lane DSP norm/requant -> act_sram)
//////////////////////////////////////////////////////////////////////////////////

module attn_ctrl #(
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
    output reg         done_o,
    output reg  [31:0] result_o,

    // Active micro-op selector
    output reg  [2:0]         cfg_op_o,

    // Session geometry config (latched on valid OP_INIT)
    output reg  [31:0]        cfg_exp_ddr_o,
    output reg  [16:0]        cfg_q_act_o,
    output reg  [4:0]         cfg_kv_mul_o,
    output reg  [4:0]         cfg_num_heads_o,
    output reg  [4:0]         cfg_num_kv_heads_o,
    output reg  [4:0]         cfg_chunks_per_head_o,
    output reg  [6:0]         cfg_kv_row_beats_o,
    output reg  [6:0]         cfg_dim_beats_o,
    output reg  [8:0]         cfg_dim_words_o,
    output reg  [7:0]         cfg_q_stride_chunks_o,
    output reg                cfg_is_mq_o,
    output reg  [2:0]         cfg_nq_m1_o,

    // Per-op tile config
    output reg  [31:0]        cfg_keys_ddr_o,
    output reg  [31:0]        cfg_values_ddr_o,
    output reg  [16:0]        cfg_out_act_o,
    output reg  [6:0]         cfg_tile_len_o,
    output reg                cfg_causal_tail_o,
    output reg  signed [15:0] cfg_causal_offset_o,
    output reg                cfg_update_max_o,
    output reg                cfg_reset_max_o,
    output reg                cfg_do_rescale_o,
    output reg  signed [31:0] cfg_score_rq_m_o,
    output reg  [5:0]         cfg_score_rq_s_o,
    output reg  signed [31:0] cfg_attend_rq_m_o,
    output reg  [5:0]         cfg_attend_rq_s_o,

    // Flash datapath handshake
    (* max_fanout = 16 *) output reg flash_start_o,
    input  wire                      flash_done_i,
    input  wire                      flash_err_i
);

    localparam [5:0] OP_INIT     = 6'd0;
    localparam [5:0] OP_SCORE    = 6'd1;
    localparam [5:0] OP_SOFTMAX  = 6'd2;
    localparam [5:0] OP_VALUE    = 6'd3;
    localparam [5:0] OP_FINALIZE = 6'd4;

    localparam [31:0] STATUS_OK  = 32'd0;
    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR = {2'd2, 30'd0};

    localparam integer ACT_BYTES = (1 << (ACT_AW + 4)); // 131072

    localparam [2:0] ST_IDLE   = 3'd0;
    localparam [2:0] ST_CHECK1 = 3'd1;
    localparam [2:0] ST_CHECK2 = 3'd2;
    localparam [2:0] ST_CHECK3 = 3'd3;
    localparam [2:0] ST_CHECK4 = 3'd4;
    localparam [2:0] ST_FLASH  = 3'd5;

    reg [2:0] state;
    reg       sess_valid_r;

    // 1-cycle input register stage breaks u_regfile -> validation/DSP critical path
    reg [5:0]  op_r;
    reg [31:0] rs1_r;
    reg [63:0] arg0_r;
    reg [63:0] arg2_r;

    // OP_INIT fields
    wire [16:0] in_q_act       = arg0_r[16:0];
    wire [3:0]  in_nq_m1_raw   = arg0_r[20:17];
    wire [2:0]  in_nq_m1       = arg0_r[19:17];
    wire [3:0]  in_nq          = {1'b0, arg0_r[19:17]} + 4'd1;
    wire [7:0]  in_kv_mul      = arg0_r[39:32];
    wire [7:0]  in_num_heads   = arg0_r[47:40];
    wire [15:0] in_head_size   = arg0_r[63:48];
    wire [4:0]  in_chunks_ph   = in_head_size[7:3];

    // OP_SCORE / OP_SOFTMAX / OP_VALUE fields
    wire [6:0]         in_tile_len      = arg0_r[6:0];
    wire               in_causal_tail   = arg0_r[7];
    wire               in_update_max    = arg0_r[8];
    wire               in_reset_max     = arg0_r[9];
    wire               in_do_rescale    = arg0_r[8];
    wire signed [15:0] in_causal_offset = $signed(arg0_r[31:16]);
    wire [5:0]         in_rq_s          = arg0_r[37:32];
    wire signed [31:0] in_rq_m          = $signed(arg2_r[31:0]);

    // OP_FINALIZE fields
    wire [16:0] in_out_act = arg0_r[16:0];

    // Stage 1: exact divisibility check (numHeads % kvMul == 0 for 1..16)
    reg       div_ok_c;
    reg [4:0] num_kv_heads_c;
    always @(*) begin
        div_ok_c       = 1'b0;
        num_kv_heads_c = 5'd0;
        if (in_kv_mul >= 8'd1 && in_kv_mul <= 8'd16 &&
            in_num_heads >= 8'd1 && in_num_heads <= 8'd16) begin
            case (in_kv_mul[4:0])
                5'd1:  begin div_ok_c = 1'b1; num_kv_heads_c = in_num_heads[4:0]; end
                5'd2:  if (in_num_heads[0]   == 1'b0) begin div_ok_c = 1'b1; num_kv_heads_c = {1'b0, in_num_heads[4:1]}; end
                5'd3:  case (in_num_heads[4:0])
                           5'd3:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd1; end
                           5'd6:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd2; end
                           5'd9:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd3; end
                           5'd12: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd4; end
                           5'd15: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd5; end
                           default: ;
                       endcase
                5'd4:  if (in_num_heads[1:0] == 2'b00) begin div_ok_c = 1'b1; num_kv_heads_c = {2'b0, in_num_heads[4:2]}; end
                5'd5:  case (in_num_heads[4:0])
                           5'd5:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd1; end
                           5'd10: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd2; end
                           5'd15: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd3; end
                           default: ;
                       endcase
                5'd6:  case (in_num_heads[4:0])
                           5'd6:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd1; end
                           5'd12: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd2; end
                           default: ;
                       endcase
                5'd7:  case (in_num_heads[4:0])
                           5'd7:  begin div_ok_c = 1'b1; num_kv_heads_c = 5'd1; end
                           5'd14: begin div_ok_c = 1'b1; num_kv_heads_c = 5'd2; end
                           default: ;
                       endcase
                5'd8:  if (in_num_heads[2:0] == 3'b000) begin div_ok_c = 1'b1; num_kv_heads_c = {3'b0, in_num_heads[4:3]}; end
                default: if (in_num_heads[4:0] == in_kv_mul[4:0]) begin div_ok_c = 1'b1; num_kv_heads_c = 5'd1; end
            endcase
        end
    end

    // Pipeline regs across ST_CHECK1..ST_CHECK3
    reg         div_ok_r;
    reg  [4:0]  num_kv_heads_r;
    reg  [11:0] dim_r;
    reg  [7:0]  q_stride_r;
    reg  [11:0] kv_dim_w_r;
    reg  [14:0] nq_dim_r;
    reg  [14:0] sess_nq_dim_r;
    reg         hs_ok_r;
    reg         dim_ok_r;
    reg         nq_ok_r;
    reg         rs1_align_ok_r;
    reg         tile_len_ok_r;
    reg         rq_s_ok_r;
    reg         op_ok_r;

    wire [11:0] kv_dim_w  = num_kv_heads_r * in_head_size[7:0];
    wire [14:0] nq_dim_w  = dim_r * in_nq;
    wire [17:0] q_end_w   = {1'b0, in_q_act} + {3'd0, nq_dim_r};
    wire [17:0] out_end_w = {1'b0, in_out_act} + {3'd0, sess_nq_dim_r};
    wire [6:0]  max_tlen  = cfg_is_mq_o ? 7'd16 : 7'd64;

    wire init_ok = div_ok_r && hs_ok_r && dim_ok_r && nq_ok_r && rs1_align_ok_r &&
                   (in_q_act[3:0] == 4'd0) &&
                   (q_end_w <= ACT_BYTES[17:0]) &&
                   (kv_dim_w_r[3:0] == 4'd0 && kv_dim_w_r <= 12'd1024 && kv_dim_w_r != 12'd0);

    wire score_ok    = sess_valid_r && rs1_align_ok_r && tile_len_ok_r;
    wire softmax_ok  = sess_valid_r && tile_len_ok_r && rq_s_ok_r;
    wire value_ok    = sess_valid_r && rs1_align_ok_r && tile_len_ok_r;
    wire finalize_ok = sess_valid_r && rq_s_ok_r && (in_out_act[3:0] == 4'd0) && (out_end_w <= ACT_BYTES[17:0]);

    reg op_ok_c;
    always @(*) begin
        case (op_r)
            OP_INIT:     op_ok_c = init_ok;
            OP_SCORE:    op_ok_c = score_ok;
            OP_SOFTMAX:  op_ok_c = softmax_ok;
            OP_VALUE:    op_ok_c = value_ok;
            OP_FINALIZE: op_ok_c = finalize_ok;
            default:     op_ok_c = 1'b0;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state                 <= ST_IDLE;
            sess_valid_r          <= 1'b0;
            op_r                  <= 6'd0;
            rs1_r                 <= 32'd0;
            arg0_r                <= 64'd0;
            arg2_r                <= 64'd0;
            div_ok_r              <= 1'b0;
            num_kv_heads_r        <= 5'd0;
            dim_r                 <= 12'd0;
            q_stride_r            <= 8'd0;
            kv_dim_w_r            <= 12'd0;
            nq_dim_r              <= 15'd0;
            sess_nq_dim_r         <= 15'd0;
            hs_ok_r               <= 1'b0;
            dim_ok_r              <= 1'b0;
            nq_ok_r               <= 1'b0;
            rs1_align_ok_r        <= 1'b0;
            tile_len_ok_r         <= 1'b0;
            rq_s_ok_r             <= 1'b0;
            op_ok_r               <= 1'b0;
            done_o                <= 1'b0;
            result_o              <= 32'd0;
            cfg_op_o              <= 3'd0;
            cfg_exp_ddr_o         <= 32'd0;
            cfg_q_act_o           <= 17'd0;
            cfg_kv_mul_o          <= 5'd0;
            cfg_num_heads_o       <= 5'd0;
            cfg_num_kv_heads_o    <= 5'd0;
            cfg_chunks_per_head_o <= 5'd0;
            cfg_kv_row_beats_o    <= 7'd0;
            cfg_dim_beats_o       <= 7'd0;
            cfg_dim_words_o       <= 9'd0;
            cfg_q_stride_chunks_o <= 8'd0;
            cfg_is_mq_o           <= 1'b0;
            cfg_nq_m1_o           <= 3'd0;
            cfg_keys_ddr_o        <= 32'd0;
            cfg_values_ddr_o      <= 32'd0;
            cfg_out_act_o         <= 17'd0;
            cfg_tile_len_o        <= 7'd0;
            cfg_causal_tail_o     <= 1'b0;
            cfg_causal_offset_o   <= 16'sd0;
            cfg_update_max_o      <= 1'b0;
            cfg_reset_max_o       <= 1'b0;
            cfg_do_rescale_o      <= 1'b0;
            cfg_score_rq_m_o      <= 32'sd0;
            cfg_score_rq_s_o      <= 6'd0;
            cfg_attend_rq_m_o     <= 32'sd0;
            cfg_attend_rq_s_o     <= 6'd0;
            flash_start_o         <= 1'b0;
        end else begin
            done_o        <= 1'b0;
            flash_start_o <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start_i) begin
                        op_r   <= op_i;
                        rs1_r  <= rs1_i;
                        arg0_r <= arg0_i;
                        arg2_r <= arg2_i;
                        state  <= ST_CHECK1;
                    end
                end

                ST_CHECK1: begin
                    div_ok_r       <= div_ok_c;
                    num_kv_heads_r <= num_kv_heads_c;
                    dim_r          <= in_num_heads[4:0] * in_head_size[7:0];
                    q_stride_r     <= in_kv_mul[4:0] * in_chunks_ph;
                    rs1_align_ok_r <= (rs1_r[3:0] == 4'd0);
                    tile_len_ok_r  <= (in_tile_len >= 7'd1) && (in_tile_len <= max_tlen);
                    rq_s_ok_r      <= (in_rq_s >= 6'd1) && (in_rq_s <= 6'd62);
                    nq_ok_r        <= (in_nq_m1_raw <= 4'd7);
                    state          <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    kv_dim_w_r <= kv_dim_w;
                    nq_dim_r   <= nq_dim_w;
                    hs_ok_r    <= (in_head_size >= 16'd8 && in_head_size <= 16'd128 && in_head_size[2:0] == 3'd0);
                    dim_ok_r   <= (dim_r <= 12'd1024 && dim_r != 12'd0);
                    state      <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    op_ok_r <= op_ok_c;
                    state   <= ST_CHECK4;
                end

                ST_CHECK4: begin
                    if (op_ok_r) begin
                        cfg_op_o <= op_r[2:0];
                        case (op_r)
                            OP_INIT: begin
                                sess_valid_r          <= 1'b1;
                                sess_nq_dim_r         <= nq_dim_r;
                                cfg_exp_ddr_o         <= rs1_r;
                                cfg_q_act_o           <= in_q_act;
                                cfg_kv_mul_o          <= in_kv_mul[4:0];
                                cfg_num_heads_o       <= in_num_heads[4:0];
                                cfg_num_kv_heads_o    <= num_kv_heads_r;
                                cfg_chunks_per_head_o <= in_chunks_ph;
                                cfg_kv_row_beats_o    <= kv_dim_w_r[10:4];
                                cfg_dim_beats_o       <= dim_r[10:4];
                                cfg_dim_words_o       <= dim_r[10:2];
                                cfg_q_stride_chunks_o <= q_stride_r;
                                cfg_is_mq_o           <= (in_nq_m1 != 3'd0);
                                cfg_nq_m1_o           <= in_nq_m1;
                            end
                            OP_SCORE: begin
                                cfg_keys_ddr_o      <= rs1_r;
                                cfg_tile_len_o      <= in_tile_len;
                                cfg_causal_tail_o   <= in_causal_tail;
                                cfg_causal_offset_o <= in_causal_offset;
                                cfg_update_max_o    <= in_update_max;
                                cfg_reset_max_o     <= in_reset_max;
                            end
                            OP_SOFTMAX: begin
                                cfg_tile_len_o      <= in_tile_len;
                                cfg_causal_tail_o   <= in_causal_tail;
                                cfg_causal_offset_o <= in_causal_offset;
                                cfg_do_rescale_o    <= in_do_rescale;
                                cfg_score_rq_m_o    <= in_rq_m;
                                cfg_score_rq_s_o    <= in_rq_s;
                            end
                            OP_VALUE: begin
                                cfg_values_ddr_o <= rs1_r;
                                cfg_tile_len_o   <= in_tile_len;
                            end
                            OP_FINALIZE: begin
                                cfg_out_act_o     <= in_out_act;
                                cfg_attend_rq_m_o <= in_rq_m;
                                cfg_attend_rq_s_o <= in_rq_s;
                            end
                            default: ;
                        endcase
                        flash_start_o <= 1'b1;
                        state         <= ST_FLASH;
                    end else begin
                        done_o   <= 1'b1;
                        result_o <= STATUS_BAD;
                        state    <= ST_IDLE;
                    end
                end

                ST_FLASH: begin
                    if (flash_done_i) begin
                        if (flash_err_i && (op_r == OP_INIT)) begin
                            sess_valid_r <= 1'b0;
                        end
                        done_o   <= 1'b1;
                        result_o <= flash_err_i ? STATUS_ERR : STATUS_OK;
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
