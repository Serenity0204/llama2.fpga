`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & validation unit for the FlashAttention Engine (funct3 = 6):
//   op 2: ATTN_FLASH    (fused online-softmax FlashAttention, TILE_LEN=64)
//   op 3: ATTN_FLASH_MQ (causal multi-query FlashAttention, NQ=1..8)
//
// For OP_FLASH_MQ, arg1[3:0] packs {causal_tail, nq_m1[2:0]} because outAct is
// always 16B-aligned: outAct = {arg1[31], arg1[15:4], 4'd0}.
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

    // Latched geometry config for attn_flash_dp
    output reg  [31:0]        cfg_keys_ddr_o,
    output reg  [31:0]        cfg_values_ddr_o,
    output reg  [31:0]        cfg_exp_ddr_o,
    output reg  [16:0]        cfg_q_act_o,
    output reg  [16:0]        cfg_out_act_o,
    output reg                cfg_first_block_o,
    output reg                cfg_last_block_o,
    output reg  [12:0]        cfg_block_len_o,
    output reg  [4:0]         cfg_kv_mul_o,
    output reg  [4:0]         cfg_num_heads_o,
    output reg  [4:0]         cfg_num_kv_heads_o,
    output reg  [4:0]         cfg_chunks_per_head_o,
    output reg  [6:0]         cfg_kv_row_beats_o,
    output reg  [6:0]         cfg_dim_beats_o,
    output reg  [8:0]         cfg_dim_words_o,
    output reg  [7:0]         cfg_q_stride_chunks_o,
    output reg  signed [31:0] cfg_score_rq_m_o,
    output reg  [5:0]         cfg_score_rq_s_o,
    output reg  signed [31:0] cfg_attend_rq_m_o,
    output reg  [5:0]         cfg_attend_rq_s_o,
    output reg                cfg_is_mq_o,
    output reg  [2:0]         cfg_nq_m1_o,
    output reg                cfg_causal_tail_o,

    // Flash datapath handshake
    (* max_fanout = 16 *) output reg flash_start_o,
    input  wire                      flash_done_i,
    input  wire                      flash_err_i
);

    localparam [5:0]  OP_FLASH    = 6'd2;
    localparam [5:0]  OP_FLASH_MQ = 6'd3;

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

    reg [2:0]  state;

    // 1-cycle input register stage breaks u_regfile -> validation/DSP critical path
    reg [5:0]  op_r;
    reg [31:0] rs1_r;
    reg [31:0] rs2_r;
    reg [63:0] arg0_r;
    reg [63:0] arg1_r;
    reg [63:0] arg2_r;

    // Decode registered command fields (17-bit act_sram addresses: arg1[31:30] = {out_act_hi, q_act_hi})
    wire [16:0] in_q_act       = {arg1_r[30], arg0_r[15:0]};
    wire [15:0] in_block_len   = arg0_r[31:16];
    wire [7:0]  in_kv_mul      = arg0_r[39:32];
    wire [7:0]  in_num_heads   = arg0_r[47:40];
    wire [15:0] in_head_size   = arg0_r[63:48];
    wire [16:0] in_out_act     = {arg1_r[31], arg1_r[15:0]};
    wire [16:0] in_out_act_mq  = {arg1_r[31], arg1_r[15:4], 4'd0};
    wire        in_first_block = arg1_r[16];
    wire        in_last_block  = arg1_r[17];
    wire [5:0]  in_score_rq_s  = arg1_r[23:18];
    wire [5:0]  in_attend_rq_s = arg1_r[29:24];
    wire [31:0] in_exp_ddr     = arg1_r[63:32];

    // OP_FLASH_MQ packs {causal_tail, nq_m1[2:0]} in arg1[3:0] (outAct is 16B-aligned)
    wire [2:0]  in_nq_m1       = arg1_r[2:0];
    wire [3:0]  in_nq          = {1'b0, arg1_r[2:0]} + 4'd1;
    wire        in_causal_tail = arg1_r[3];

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

    wire [4:0] in_chunks_ph = in_head_size[7:3];

    // Registered between ST_CHECK1 and ST_CHECK2
    reg         div_ok_r;
    reg  [4:0]  num_kv_heads_r;
    reg  [11:0] dim_r;
    reg  [7:0]  q_stride_r;

    // Registered between ST_CHECK2 and ST_CHECK3
    reg  [11:0] kv_dim_w_r;
    reg  [14:0] nq_dim_r;
    reg         q_end_ok_r;
    reg         out_end_ok_r;
    reg         hs_ok_r;
    reg         dim_ok_r;
    reg         rs_ok_r;
    reg         flash_ok_r;
    reg         flash_mq_ok_r;

    wire [11:0] kv_dim_w   = num_kv_heads_r * in_head_size[7:0];
    wire [14:0] nq_dim_w   = dim_r * in_nq;
    wire [17:0] q_end      = {1'b0, in_q_act} + {6'd0, dim_r};
    wire [17:0] out_end    = {1'b0, in_out_act} + {6'd0, dim_r};
    wire [17:0] q_end_mq   = {1'b0, in_q_act} + {3'd0, nq_dim_r};
    wire [17:0] out_end_mq = {1'b0, in_out_act_mq} + {3'd0, nq_dim_r};

    wire common_ok = div_ok_r && hs_ok_r && dim_ok_r &&
                     (kv_dim_w_r[3:0] == 4'd0 && kv_dim_w_r <= 12'd1024 && kv_dim_w_r != 12'd0);

    wire flash_common_ok = common_ok && rs_ok_r &&
                           (in_exp_ddr[3:0] == 4'd0) &&
                           (in_q_act[3:0] == 4'd0) &&
                           (in_block_len >= 16'd1 && in_block_len <= 16'd4096) &&
                           (in_score_rq_s >= 6'd1 && in_score_rq_s <= 6'd62) &&
                           (in_attend_rq_s >= 6'd1 && in_attend_rq_s <= 6'd62);

    wire flash_ok = (op_r == OP_FLASH) && flash_common_ok &&
                    q_end_ok_r &&
                    (!in_last_block || ((in_out_act[3:0] == 4'd0) && out_end_ok_r));

    wire flash_mq_ok = (op_r == OP_FLASH_MQ) && flash_common_ok &&
                       (!in_causal_tail || (in_block_len >= {12'd0, in_nq})) &&
                       (q_end_mq <= ACT_BYTES[17:0]) &&
                       (!in_last_block || (out_end_mq <= ACT_BYTES[17:0]));

    always @(posedge clk) begin
        if (!rst_n) begin
            state                 <= ST_IDLE;
            op_r                  <= 6'd0;
            rs1_r                 <= 32'd0;
            rs2_r                 <= 32'd0;
            arg0_r                <= 64'd0;
            arg1_r                <= 64'd0;
            arg2_r                <= 64'd0;
            div_ok_r              <= 1'b0;
            num_kv_heads_r        <= 5'd0;
            dim_r                 <= 12'd0;
            q_stride_r            <= 8'd0;
            kv_dim_w_r            <= 12'd0;
            nq_dim_r              <= 15'd0;
            q_end_ok_r            <= 1'b0;
            out_end_ok_r          <= 1'b0;
            hs_ok_r               <= 1'b0;
            dim_ok_r              <= 1'b0;
            rs_ok_r               <= 1'b0;
            flash_ok_r            <= 1'b0;
            flash_mq_ok_r         <= 1'b0;
            done_o                <= 1'b0;
            result_o              <= 32'd0;
            cfg_keys_ddr_o        <= 32'd0;
            cfg_values_ddr_o      <= 32'd0;
            cfg_exp_ddr_o         <= 32'd0;
            cfg_q_act_o           <= 17'd0;
            cfg_out_act_o         <= 17'd0;
            cfg_first_block_o     <= 1'b0;
            cfg_last_block_o      <= 1'b0;
            cfg_block_len_o       <= 13'd0;
            cfg_kv_mul_o          <= 5'd0;
            cfg_num_heads_o       <= 5'd0;
            cfg_num_kv_heads_o    <= 5'd0;
            cfg_chunks_per_head_o <= 5'd0;
            cfg_kv_row_beats_o    <= 7'd0;
            cfg_dim_beats_o       <= 7'd0;
            cfg_dim_words_o       <= 9'd0;
            cfg_q_stride_chunks_o <= 8'd0;
            cfg_score_rq_m_o      <= 32'sd0;
            cfg_score_rq_s_o      <= 6'd0;
            cfg_attend_rq_m_o     <= 32'sd0;
            cfg_attend_rq_s_o     <= 6'd0;
            cfg_is_mq_o           <= 1'b0;
            cfg_nq_m1_o           <= 3'd0;
            cfg_causal_tail_o     <= 1'b0;
            flash_start_o         <= 1'b0;
        end else begin
            done_o        <= 1'b0;
            flash_start_o <= 1'b0;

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
                    div_ok_r       <= div_ok_c;
                    num_kv_heads_r <= num_kv_heads_c;
                    dim_r          <= in_num_heads[4:0] * in_head_size[7:0];
                    q_stride_r     <= in_kv_mul[4:0] * in_chunks_ph;

                    cfg_keys_ddr_o        <= rs1_r;
                    cfg_values_ddr_o      <= rs2_r;
                    cfg_exp_ddr_o         <= in_exp_ddr;
                    cfg_q_act_o           <= in_q_act;
                    cfg_out_act_o         <= (op_r == OP_FLASH_MQ) ? in_out_act_mq : in_out_act;
                    cfg_first_block_o     <= in_first_block;
                    cfg_last_block_o      <= in_last_block;
                    cfg_block_len_o       <= in_block_len[12:0];
                    cfg_kv_mul_o          <= in_kv_mul[4:0];
                    cfg_num_heads_o       <= in_num_heads[4:0];
                    cfg_chunks_per_head_o <= in_chunks_ph;
                    cfg_score_rq_m_o      <= $signed(arg2_r[31:0]);
                    cfg_score_rq_s_o      <= in_score_rq_s;
                    cfg_attend_rq_m_o     <= $signed(arg2_r[63:32]);
                    cfg_attend_rq_s_o     <= in_attend_rq_s;
                    cfg_is_mq_o           <= (op_r == OP_FLASH_MQ);
                    cfg_nq_m1_o           <= (op_r == OP_FLASH_MQ) ? in_nq_m1 : 3'd0;
                    cfg_causal_tail_o     <= (op_r == OP_FLASH_MQ) ? in_causal_tail : 1'b0;
                    state                 <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    kv_dim_w_r            <= kv_dim_w;
                    nq_dim_r              <= nq_dim_w;
                    q_end_ok_r            <= (q_end   <= ACT_BYTES[17:0]);
                    out_end_ok_r          <= (out_end <= ACT_BYTES[17:0]);
                    hs_ok_r               <= (in_head_size >= 16'd8 && in_head_size <= 16'd128 && in_head_size[2:0] == 3'd0);
                    dim_ok_r              <= (dim_r <= 12'd1024 && dim_r != 12'd0);
                    rs_ok_r               <= (rs1_r[3:0] == 4'd0) && (rs2_r[3:0] == 4'd0);

                    cfg_num_kv_heads_o    <= num_kv_heads_r;
                    cfg_dim_beats_o       <= dim_r[10:4];
                    cfg_dim_words_o       <= dim_r[10:2];
                    cfg_q_stride_chunks_o <= q_stride_r;
                    state                 <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    cfg_kv_row_beats_o <= kv_dim_w_r[10:4];
                    flash_ok_r         <= flash_ok;
                    flash_mq_ok_r      <= flash_mq_ok;
                    state              <= ST_CHECK4;
                end

                ST_CHECK4: begin
                    if (flash_ok_r || flash_mq_ok_r) begin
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
