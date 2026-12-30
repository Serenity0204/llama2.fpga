`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control & validation unit for the Block Attention Kernel Engine (funct3 = 6):
//   op 0: ATTN_SCORES (MHA & GQA, headSize multiple of 8 up to 128)
//   op 1: ATTN_VALUES (supports accumulate mode for paged/blocked KV cache)
//   op 2: ATTN_FLASH  (fused online-softmax FlashAttention, TILE_LEN=64)
//////////////////////////////////////////////////////////////////////////////////

module attn_ctrl #(
    parameter integer ACT_AW = 12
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

    // Selected datapath mode (0=scores, 1=values, 2=flash)
    (* max_fanout = 16 *) output reg  [1:0]  op_mode_o,

    // Shared geometry config latched for datapaths
    output reg  [31:0]        cfg_ddr_addr_o,
    output reg  [31:0]        cfg_scores_ddr_o,
    output reg  [31:0]        cfg_exp_ddr_o,
    output reg  [15:0]        cfg_act_base_o,
    output reg  [15:0]        cfg_acc_act_o,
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

    // Sub-unit handshakes
    output reg         score_start_o,
    input  wire        score_done_i,
    input  wire        score_err_i,

    output reg         value_start_o,
    input  wire        value_done_i,
    input  wire        value_err_i,

    output reg         flash_start_o,
    input  wire        flash_done_i,
    input  wire        flash_err_i
);

    localparam [5:0]  OP_SCORES  = 6'd0;
    localparam [5:0]  OP_VALUES  = 6'd1;
    localparam [5:0]  OP_FLASH   = 6'd2;

    localparam [31:0] STATUS_OK  = 32'd0;
    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR = {2'd2, 30'd0};

    localparam integer ACT_BYTES = (1 << (ACT_AW + 4)); // 65536

    localparam [2:0] ST_IDLE   = 3'd0;
    localparam [2:0] ST_CHECK1 = 3'd1;
    localparam [2:0] ST_CHECK2 = 3'd2;
    localparam [2:0] ST_CHECK3 = 3'd3;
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

    // Decode registered command fields
    wire [15:0] in_act_base    = arg0_r[15:0];
    wire [15:0] in_block_len   = arg0_r[31:16];
    wire [7:0]  in_kv_mul      = arg0_r[39:32];
    wire [7:0]  in_num_heads   = arg0_r[47:40];
    wire [15:0] in_head_size   = arg0_r[63:48];
    wire [15:0] in_acc_act     = arg1_r[15:0];
    wire        in_first_block = arg1_r[16];
    wire        in_last_block  = arg1_r[17];
    wire [5:0]  in_score_rq_s  = arg1_r[23:18];
    wire [5:0]  in_attend_rq_s = arg1_r[29:24];
    wire [31:0] in_exp_ddr     = arg1_r[63:32];

    // Stage 1: exact divisibility check (numHeads % kvMul == 0 for 1..16)
    reg       div_ok_c;
    reg [4:0] num_kv_heads_c;
    integer k;
    always @(*) begin
        div_ok_c       = 1'b0;
        num_kv_heads_c = 5'd0;
        if (in_kv_mul >= 8'd1 && in_kv_mul <= 8'd16 &&
            in_num_heads >= 8'd1 && in_num_heads <= 8'd16) begin
            for (k = 1; k <= 16; k = k + 1) begin
                if (k[4:0] * in_kv_mul[4:0] == {2'd0, in_num_heads}) begin
                    div_ok_c       = 1'b1;
                    num_kv_heads_c = k[4:0];
                end
            end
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
    reg         probs_end_ok_r;
    reg         acc_end_ok_r;
    reg         q_end_ok_r;
    reg         out_end_ok_r;

    wire [11:0] kv_dim_w   = num_kv_heads_r * in_head_size[7:0];
    wire [18:0] probs_end  = {3'd0, in_act_base} + {1'b0, probs_bytes_r};
    wire [16:0] acc_end    = {1'b0, in_acc_act} + {3'd0, dim_r, 2'b00};
    wire [16:0] q_end      = {1'b0, in_act_base} + {5'd0, dim_r};
    wire [16:0] out_end    = {1'b0, in_acc_act} + {5'd0, dim_r};

    wire common_ok = div_ok_r &&
                     (in_head_size >= 16'd8 && in_head_size <= 16'd128 && in_head_size[2:0] == 3'd0) &&
                     (kv_dim_w_r[3:0] == 4'd0 && kv_dim_w_r <= 12'd1024 && kv_dim_w_r != 12'd0) &&
                     (dim_r <= 12'd1024 && dim_r != 12'd0);

    wire score_ok = (op_r == OP_SCORES) && common_ok &&
                    (rs1_r[3:0] == 4'd0) &&
                    (rs2_r[3:0] == 4'd0) &&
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

    wire flash_ok = (op_r == OP_FLASH) && common_ok &&
                    (rs1_r[3:0] == 4'd0) &&
                    (rs2_r[3:0] == 4'd0) &&
                    (in_exp_ddr[3:0] == 4'd0) &&
                    (in_act_base[3:0] == 4'd0) &&
                    q_end_ok_r &&
                    (in_block_len >= 16'd1 && in_block_len <= 16'd4096) &&
                    (in_score_rq_s >= 6'd1 && in_score_rq_s <= 6'd62) &&
                    (in_attend_rq_s >= 6'd1 && in_attend_rq_s <= 6'd62) &&
                    (!in_last_block || ((in_acc_act[3:0] == 4'd0) && out_end_ok_r));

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
            sr_beats_r            <= 3'd0;
            probs_bytes_r         <= 18'd0;
            q_stride_r            <= 8'd0;
            kv_dim_w_r            <= 12'd0;
            probs_end_ok_r        <= 1'b0;
            acc_end_ok_r          <= 1'b0;
            q_end_ok_r            <= 1'b0;
            out_end_ok_r          <= 1'b0;
            done_o                <= 1'b0;
            result_o              <= 32'd0;
            op_mode_o             <= 2'd0;
            cfg_ddr_addr_o        <= 32'd0;
            cfg_scores_ddr_o      <= 32'd0;
            cfg_exp_ddr_o         <= 32'd0;
            cfg_act_base_o        <= 16'd0;
            cfg_acc_act_o         <= 16'd0;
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
                    state                 <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    kv_dim_w_r            <= kv_dim_w;
                    probs_end_ok_r        <= (probs_end <= ACT_BYTES[18:0]);
                    acc_end_ok_r          <= (acc_end   <= ACT_BYTES[16:0]);
                    q_end_ok_r            <= (q_end     <= ACT_BYTES[16:0]);
                    out_end_ok_r          <= (out_end   <= ACT_BYTES[16:0]);

                    cfg_num_kv_heads_o    <= num_kv_heads_r;
                    cfg_dim_beats_o       <= dim_r[10:4];
                    cfg_dim_words_o       <= dim_r[10:2];
                    cfg_score_row_beats_o <= sr_beats_r;
                    cfg_q_stride_chunks_o <= q_stride_r;
                    state                 <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    cfg_kv_row_beats_o    <= kv_dim_w_r[10:4];

                    if (score_ok) begin
                        op_mode_o     <= 2'd0;
                        score_start_o <= 1'b1;
                        state         <= ST_SCORE;
                    end else if (value_ok) begin
                        op_mode_o     <= 2'd1;
                        value_start_o <= 1'b1;
                        state         <= ST_VALUE;
                    end else if (flash_ok) begin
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
