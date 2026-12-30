`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & validation unit for the Block Attention Kernel Engine (funct3 = 6):
//   op 0: ATTN_SCORES   (MHA & GQA, headSize multiple of 8 up to 128)
//   op 1: ATTN_VALUES   (supports accumulate mode for paged/blocked KV cache)
//   op 2: ATTN_FLASH    (fused online-softmax FlashAttention, TILE_LEN=64)
//   op 3: ATTN_FLASH_MQ (multi-query causal/tree FlashAttention + paged KV)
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
    input  wire [63:0] arg3_i,
    output reg         done_o,
    output reg  [31:0] result_o,

    // Selected datapath mode (0=scores, 1=values, 2=flash)
    (* max_fanout = 16 *) output reg  [1:0]  op_mode_o,

    // Shared geometry config latched for datapaths
    output reg  [31:0]        cfg_ddr_addr_o,
    output reg  [31:0]        cfg_scores_ddr_o,
    output reg  [31:0]        cfg_exp_ddr_o,
    output reg  [16:0]        cfg_act_base_o,
    output reg  [16:0]        cfg_acc_act_o,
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
    output reg  [2:0]         cfg_score_row_beats_o,
    output reg  [7:0]         cfg_q_stride_chunks_o,
    output reg                cfg_accumulate_o,
    output reg  signed [31:0] cfg_score_rq_m_o,
    output reg  [5:0]         cfg_score_rq_s_o,
    output reg  signed [31:0] cfg_attend_rq_m_o,
    output reg  [5:0]         cfg_attend_rq_s_o,

    // H5c MQ / Tree / Paged KV config
    output reg                cfg_is_mq_o,
    output reg  [2:0]         cfg_nq_m1_o,
    output reg                cfg_causal_tail_o,
    output reg                cfg_paged_mode_o,
    output reg  [1:0]         cfg_page_len_code_o,
    output reg                cfg_use_tree_mask_o,
    output reg  [27:0]        cfg_tree_mask_o,
    output reg  [16:0]        cfg_k_ptab_act_o,
    output reg  [16:0]        cfg_v_ptab_act_o,

    // Sub-unit handshakes
    output reg         score_start_o,
    input  wire        score_done_i,
    input  wire        score_err_i,

    output reg         value_start_o,
    input  wire        value_done_i,
    input  wire        value_err_i,

    (* max_fanout = 16 *) output reg         flash_start_o,
    input  wire        flash_done_i,
    input  wire        flash_err_i,
    input  wire        flash_bad_i
);

    localparam [5:0]  OP_SCORES   = 6'd0;
    localparam [5:0]  OP_VALUES   = 6'd1;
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
    localparam [2:0] ST_CHECK4 = 3'd7;
    localparam [2:0] ST_SCORE  = 3'd4;
    localparam [2:0] ST_VALUE  = 3'd5;
    localparam [2:0] ST_FLASH  = 3'd6;

    reg [2:0]  state;

    // 1-cycle input register stage breaks u_regfile -> validation/DSP critical path
    reg [5:0]  op_r;
    reg [31:0] rs1_r;
    reg [31:0] rs2_r;
    reg [63:0] arg0_r;
    reg [63:0] arg1_r;
    reg [63:0] arg2_r;
    reg [63:0] arg3_r;

    // Decode registered command fields (17-bit act_sram addresses: arg1[31:30] = {acc_act_hi, act_base_hi})
    wire [16:0] in_act_base    = {arg1_r[30], arg0_r[15:0]};
    wire [15:0] in_block_len   = arg0_r[31:16];
    wire [7:0]  in_kv_mul      = arg0_r[39:32];
    wire [7:0]  in_num_heads   = arg0_r[47:40];
    wire [15:0] in_head_size   = arg0_r[63:48];
    wire [16:0] in_acc_act     = {arg1_r[31], arg1_r[15:0]};
    wire        in_first_block = arg1_r[16];
    wire        in_last_block  = arg1_r[17];
    wire [5:0]  in_score_rq_s  = arg1_r[23:18];
    wire [5:0]  in_attend_rq_s = arg1_r[29:24];
    wire [31:0] in_exp_ddr     = arg1_r[63:32];

    // Decode ARG_3 fields for OP_FLASH_MQ
    wire [2:0]  in_nq_m1       = arg3_r[2:0];
    wire [3:0]  in_nq          = {1'b0, arg3_r[2:0]} + 4'd1;
    wire        in_causal_tail = arg3_r[3];
    wire        in_paged_mode  = arg3_r[4];
    wire [1:0]  in_page_code   = arg3_r[6:5];
    wire        in_use_tree    = arg3_r[7];
    wire [27:0] in_tree_mask   = arg3_r[35:8];
    wire [16:0] in_k_ptab_act  = {arg3_r[36], rs1_r[15:0]};
    wire [16:0] in_v_ptab_act  = {arg3_r[37], rs2_r[15:0]};
    wire        in_arg3_rsv_ok = (arg3_r[63:38] == 26'd0);

    // Stage 1: exact divisibility check (numHeads % kvMul == 0 for 1..16)
    // Written with exact constant compares (no CARRY4 multiplier chain) for 150 MHz timing.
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

    wire [4:0]  in_chunks_ph = in_head_size[7:3];
    wire [4:0]  in_nh_p3     = in_num_heads[4:0] + 5'd3;
    wire [2:0]  in_sr_beats  = in_nh_p3[4:2]; // 1..4 (score_row_ints = sr_beats * 4)

    // Registered between ST_CHECK1 and ST_CHECK2 to break div_ok -> multiply -> CE fanout
    reg         div_ok_r;
    reg  [4:0]  num_kv_heads_r;
    reg  [11:0] dim_r;
    reg  [2:0]  sr_beats_r;
    (* use_dsp = "no" *) reg  [17:0] probs_bytes_r;
    reg  [7:0]  q_stride_r;

    // Registered between ST_CHECK2 and ST_CHECK3 to break kv_dim_w multiply -> bounds -> CE fanout
    reg  [11:0] kv_dim_w_r;
    reg  [14:0] nq_dim_r;
    reg  [6:0]  num_pages_r;
    reg         probs_end_ok_r;
    reg         acc_end_ok_r;
    reg         q_end_ok_r;
    reg         out_end_ok_r;
    reg         hs_ok_r;
    reg         dim_ok_r;
    reg         rs_ok_r;
    reg         ptab_ok_r;
    reg         score_ok_r;
    reg         value_ok_r;
    reg         flash_ok_r;
    reg         flash_mq_ok_r;

    wire [11:0] kv_dim_w   = num_kv_heads_r * in_head_size[7:0];
    wire [14:0] nq_dim_w   = dim_r * in_nq;
    wire [18:0] probs_end  = {2'd0, in_act_base} + {1'b0, probs_bytes_r};
    wire [17:0] acc_end    = {1'b0, in_acc_act} + {4'd0, dim_r, 2'b00};
    wire [17:0] q_end      = {1'b0, in_act_base} + {6'd0, dim_r};
    wire [17:0] out_end    = {1'b0, in_acc_act} + {6'd0, dim_r};
    wire [17:0] q_end_mq   = {1'b0, in_act_base} + {3'd0, nq_dim_r};
    wire [17:0] out_end_mq = {1'b0, in_acc_act} + {3'd0, nq_dim_r};

    wire [16:0] in_bl_p15  = {1'b0, in_block_len} + 17'd15;
    wire [16:0] in_bl_p31  = {1'b0, in_block_len} + 17'd31;
    wire [16:0] in_bl_p63  = {1'b0, in_block_len} + 17'd63;
    wire [12:0] in_num_pages =
        (in_page_code == 2'd0) ? in_bl_p15[16:4] :
        (in_page_code == 2'd1) ? in_bl_p31[16:5] :
                                 in_bl_p63[16:6];
    wire [17:0] k_ptab_end = {1'b0, in_k_ptab_act} + {9'd0, num_pages_r, 2'b00};
    wire [17:0] v_ptab_end = {1'b0, in_v_ptab_act} + {9'd0, num_pages_r, 2'b00};
    wire [15:0] max_paged_bl =
        (in_page_code == 2'd0) ? 16'd1024 :
        (in_page_code == 2'd1) ? 16'd2048 :
                                 16'd4096;

    wire common_ok = div_ok_r && hs_ok_r && dim_ok_r &&
                     (kv_dim_w_r[3:0] == 4'd0 && kv_dim_w_r <= 12'd1024 && kv_dim_w_r != 12'd0);

    wire score_ok = (op_r == OP_SCORES) && common_ok && rs_ok_r &&
                    (in_act_base[3:0] == 4'd0) &&
                    (in_block_len >= 16'd1 && in_block_len <= 16'd4096) &&
                    q_end_ok_r;

    wire value_ok = (op_r == OP_VALUES) && common_ok &&
                    (rs1_r[3:0] == 4'd0) &&
                    (in_act_base[3:0] == 4'd0) &&
                    (in_acc_act[3:0] == 4'd0) &&
                    (in_block_len >= 16'd1 && in_block_len <= 16'd512) &&
                    probs_end_ok_r &&
                    acc_end_ok_r;

    wire flash_common_ok = common_ok &&
                           (in_exp_ddr[3:0] == 4'd0) &&
                           (in_act_base[3:0] == 4'd0) &&
                           (in_block_len >= 16'd1 && in_block_len <= 16'd4096) &&
                           (in_score_rq_s >= 6'd1 && in_score_rq_s <= 6'd62) &&
                           (in_attend_rq_s >= 6'd1 && in_attend_rq_s <= 6'd62);

    wire flash_ok = (op_r == OP_FLASH) && flash_common_ok && rs_ok_r &&
                    q_end_ok_r &&
                    (!in_last_block || ((in_acc_act[3:0] == 4'd0) && out_end_ok_r));

    wire flash_mq_ok = (op_r == OP_FLASH_MQ) && flash_common_ok &&
                       in_arg3_rsv_ok &&
                       (in_page_code != 2'd3) &&
                       (!in_causal_tail || (in_block_len >= {12'd0, in_nq})) &&
                       (q_end_mq <= ACT_BYTES[17:0]) &&
                       (!in_last_block || ((in_acc_act[3:0] == 4'd0) && (out_end_mq <= ACT_BYTES[17:0]))) &&
                       (in_paged_mode ? (ptab_ok_r && (in_block_len <= max_paged_bl) &&
                                         (k_ptab_end <= ACT_BYTES[17:0]) && (v_ptab_end <= ACT_BYTES[17:0]))
                                      : rs_ok_r);

    always @(posedge clk) begin
        if (!rst_n) begin
            state                 <= ST_IDLE;
            op_r                  <= 6'd0;
            rs1_r                 <= 32'd0;
            rs2_r                 <= 32'd0;
            arg0_r                <= 64'd0;
            arg1_r                <= 64'd0;
            arg2_r                <= 64'd0;
            arg3_r                <= 64'd0;
            div_ok_r              <= 1'b0;
            num_kv_heads_r        <= 5'd0;
            dim_r                 <= 12'd0;
            sr_beats_r            <= 3'd0;
            probs_bytes_r         <= 18'd0;
            q_stride_r            <= 8'd0;
            kv_dim_w_r            <= 12'd0;
            nq_dim_r              <= 15'd0;
            num_pages_r           <= 7'd0;
            probs_end_ok_r        <= 1'b0;
            acc_end_ok_r          <= 1'b0;
            q_end_ok_r            <= 1'b0;
            out_end_ok_r          <= 1'b0;
            hs_ok_r               <= 1'b0;
            dim_ok_r              <= 1'b0;
            rs_ok_r               <= 1'b0;
            ptab_ok_r             <= 1'b0;
            score_ok_r            <= 1'b0;
            value_ok_r            <= 1'b0;
            flash_ok_r            <= 1'b0;
            flash_mq_ok_r         <= 1'b0;
            done_o                <= 1'b0;
            result_o              <= 32'd0;
            op_mode_o             <= 2'd0;
            cfg_ddr_addr_o        <= 32'd0;
            cfg_scores_ddr_o      <= 32'd0;
            cfg_exp_ddr_o         <= 32'd0;
            cfg_act_base_o        <= 17'd0;
            cfg_acc_act_o         <= 17'd0;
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
            cfg_score_row_beats_o <= 3'd0;
            cfg_q_stride_chunks_o <= 8'd0;
            cfg_accumulate_o      <= 1'b0;
            cfg_score_rq_m_o      <= 32'sd0;
            cfg_score_rq_s_o      <= 6'd0;
            cfg_attend_rq_m_o     <= 32'sd0;
            cfg_attend_rq_s_o     <= 6'd0;
            cfg_is_mq_o           <= 1'b0;
            cfg_nq_m1_o           <= 3'd0;
            cfg_causal_tail_o     <= 1'b0;
            cfg_paged_mode_o      <= 1'b0;
            cfg_page_len_code_o   <= 2'd0;
            cfg_use_tree_mask_o   <= 1'b0;
            cfg_tree_mask_o       <= 28'd0;
            cfg_k_ptab_act_o      <= 17'd0;
            cfg_v_ptab_act_o      <= 17'd0;
            score_start_o         <= 1'b0;
            value_start_o         <= 1'b0;
            flash_start_o         <= 1'b0;
        end else begin
            done_o        <= 1'b0;
            score_start_o <= 1'b0;
            value_start_o <= 1'b0;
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
                        arg3_r <= arg3_i;
                        state  <= ST_CHECK1;
                    end
                end

                ST_CHECK1: begin
                    div_ok_r       <= div_ok_c;
                    num_kv_heads_r <= num_kv_heads_c;
                    dim_r          <= in_num_heads[4:0] * in_head_size[7:0];
                    sr_beats_r     <= in_sr_beats;
                    probs_bytes_r  <= in_block_len * {in_sr_beats, 4'd0};
                    q_stride_r     <= in_kv_mul[4:0] * in_chunks_ph;

                    // Pre-latch static config unconditionally (zero CE fanout from score_ok/value_ok/flash_ok)
                    cfg_ddr_addr_o        <= rs1_r;
                    cfg_scores_ddr_o      <= rs2_r;
                    cfg_exp_ddr_o         <= in_exp_ddr;
                    cfg_act_base_o        <= in_act_base;
                    cfg_acc_act_o         <= in_acc_act;
                    cfg_first_block_o     <= in_first_block;
                    cfg_last_block_o      <= in_last_block;
                    cfg_block_len_o       <= in_block_len[12:0];
                    cfg_kv_mul_o          <= in_kv_mul[4:0];
                    cfg_num_heads_o       <= in_num_heads[4:0];
                    cfg_chunks_per_head_o <= in_chunks_ph;
                    cfg_accumulate_o      <= rs2_r[0];
                    cfg_score_rq_m_o      <= $signed(arg2_r[31:0]);
                    cfg_score_rq_s_o      <= in_score_rq_s;
                    cfg_attend_rq_m_o     <= $signed(arg2_r[63:32]);
                    cfg_attend_rq_s_o     <= in_attend_rq_s;
                    cfg_is_mq_o           <= (op_r == OP_FLASH_MQ);
                    cfg_nq_m1_o           <= (op_r == OP_FLASH_MQ) ? in_nq_m1 : 3'd0;
                    cfg_causal_tail_o     <= (op_r == OP_FLASH_MQ) ? in_causal_tail : 1'b0;
                    cfg_paged_mode_o      <= (op_r == OP_FLASH_MQ) ? in_paged_mode : 1'b0;
                    cfg_page_len_code_o   <= (op_r == OP_FLASH_MQ) ? in_page_code : 2'd0;
                    cfg_use_tree_mask_o   <= (op_r == OP_FLASH_MQ) ? in_use_tree : 1'b0;
                    cfg_tree_mask_o       <= (op_r == OP_FLASH_MQ) ? in_tree_mask : 28'd0;
                    cfg_k_ptab_act_o      <= in_k_ptab_act;
                    cfg_v_ptab_act_o      <= in_v_ptab_act;
                    state                 <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    kv_dim_w_r            <= kv_dim_w;
                    nq_dim_r              <= nq_dim_w;
                    num_pages_r           <= in_num_pages[6:0];
                    probs_end_ok_r        <= (probs_end <= ACT_BYTES[18:0]);
                    acc_end_ok_r          <= (acc_end   <= ACT_BYTES[17:0]);
                    q_end_ok_r            <= (q_end     <= ACT_BYTES[17:0]);
                    out_end_ok_r          <= (out_end   <= ACT_BYTES[17:0]);
                    hs_ok_r               <= (in_head_size >= 16'd8 && in_head_size <= 16'd128 && in_head_size[2:0] == 3'd0);
                    dim_ok_r              <= (dim_r <= 12'd1024 && dim_r != 12'd0);
                    rs_ok_r               <= (rs1_r[3:0] == 4'd0) && (rs2_r[3:0] == 4'd0);
                    ptab_ok_r             <= (rs1_r[31:16] == 16'd0) && (rs1_r[3:0] == 4'd0) &&
                                             (rs2_r[31:16] == 16'd0) && (rs2_r[3:0] == 4'd0);

                    cfg_num_kv_heads_o    <= num_kv_heads_r;
                    cfg_dim_beats_o       <= dim_r[10:4];
                    cfg_dim_words_o       <= dim_r[10:2];
                    cfg_score_row_beats_o <= sr_beats_r;
                    cfg_q_stride_chunks_o <= q_stride_r;
                    state                 <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    cfg_kv_row_beats_o <= kv_dim_w_r[10:4];
                    score_ok_r         <= score_ok;
                    value_ok_r         <= value_ok;
                    flash_ok_r         <= flash_ok;
                    flash_mq_ok_r      <= flash_mq_ok;
                    state              <= ST_CHECK4;
                end

                ST_CHECK4: begin
                    if (score_ok_r) begin
                        op_mode_o     <= 2'd0;
                        score_start_o <= 1'b1;
                        state         <= ST_SCORE;
                    end else if (value_ok_r) begin
                        op_mode_o     <= 2'd1;
                        value_start_o <= 1'b1;
                        state         <= ST_VALUE;
                    end else if (flash_ok_r || flash_mq_ok_r) begin
                        op_mode_o     <= 2'd2;
                        flash_start_o <= 1'b1;
                        state         <= ST_FLASH;
                    end else begin
                        done_o   <= 1'b1;
                        result_o <= STATUS_BAD;
                        state    <= ST_IDLE;
                    end
                end

                ST_SCORE: begin
                    if (score_done_i) begin
                        done_o   <= 1'b1;
                        result_o <= score_err_i ? STATUS_ERR : STATUS_OK;
                        state    <= ST_IDLE;
                    end
                end

                ST_VALUE: begin
                    if (value_done_i) begin
                        done_o   <= 1'b1;
                        result_o <= value_err_i ? STATUS_ERR : STATUS_OK;
                        state    <= ST_IDLE;
                    end
                end

                ST_FLASH: begin
                    if (flash_done_i) begin
                        done_o   <= 1'b1;
                        result_o <= flash_bad_i ? STATUS_BAD : (flash_err_i ? STATUS_ERR : STATUS_OK);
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
