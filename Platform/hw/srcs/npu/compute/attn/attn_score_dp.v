`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Attention score datapath (ATTN_SCORES, op 0):
//   - Preloads Q (up to 1024 B) from act_sram into even/odd 64-bit Q buffers
//   - Streams K rows (blockLen * kvDim bytes) from DDR via axi_rd_dma
//   - Supports MHA (kvMul=1) and GQA (kvMul=1..16), headSize=8..128 (mult of 8)
//   - Streams int32 scores (padded to multiple of 4 per position) to axi_wr_dma
//////////////////////////////////////////////////////////////////////////////////

module attn_score_dp #(
    parameter integer ACT_AW = 11
) (
    input  wire              clk,
    input  wire              rst_n,

    input  wire              start_i,
    input  wire [31:0]       keys_ddr_i,
    input  wire [31:0]       scores_ddr_i,
    input  wire [15:0]       q_act_i,
    input  wire [12:0]       block_len_i,
    input  wire [4:0]        kv_mul_i,
    input  wire [4:0]        num_heads_i,
    input  wire [4:0]        num_kv_heads_i,
    input  wire [4:0]        chunks_per_head_i,
    input  wire [6:0]        kv_row_beats_i,
    input  wire [6:0]        dim_beats_i,
    input  wire [2:0]        score_row_beats_i,
    input  wire [7:0]        q_stride_chunks_i,

    output reg               done_o,
    output reg               err_o,

    // act_sram read port (Q preload)
    output wire              sram_rd_en_o,
    output wire [ACT_AW-1:0] sram_rd_addr_o,
    input  wire [127:0]      sram_rd_data_i,

    // Read DMA interface
    output reg               rd_cmd_valid_o,
    input  wire              rd_cmd_ready_i,
    output reg  [31:0]       rd_cmd_addr_o,
    output reg  [23:0]       rd_cmd_row_beats_o,
    output wire [31:0]       rd_cmd_row_stride_o,
    output wire [15:0]       rd_cmd_num_rows_o,
    input  wire              rd_out_valid_i,
    input  wire [127:0]      rd_out_data_i,
    output wire              rd_out_ready_o,
    input  wire              rd_busy_i,
    input  wire              rd_err_i,

    // Write DMA interface
    output reg               wr_cmd_valid_o,
    input  wire              wr_cmd_ready_i,
    output reg  [31:0]       wr_cmd_addr_o,
    output reg  [23:0]       wr_cmd_total_beats_o,
    output reg               wr_in_valid_o,
    input  wire              wr_in_ready_i,
    output reg  [127:0]      wr_in_data_o,
    output wire [15:0]       wr_in_strb_o,
    input  wire              wr_busy_i,
    input  wire              wr_err_i
);

    localparam [3:0] ST_IDLE        = 4'd0;
    localparam [3:0] ST_LOAD_Q      = 4'd1;
    localparam [3:0] ST_ISSUE_DMA   = 4'd2;
    localparam [3:0] ST_WAIT_K      = 4'd3;
    localparam [3:0] ST_PROC_K      = 4'd4;
    localparam [3:0] ST_ROW_DRAIN   = 4'd5;
    localparam [3:0] ST_PUSH_SCORES = 4'd6;
    localparam [3:0] ST_WAIT_DMA    = 4'd7;

    reg [3:0] state;

    // Even/odd 64-bit Q buffers (each 64 x 64b, 1 write port + 1 async read port)
    reg [63:0] q_even [0:63];
    reg [63:0] q_odd  [0:63];

    // Score accumulators (16 heads)
    reg signed [31:0] score_acc [0:15];

    // Preload Q state
    reg [6:0]        q_ld_cnt;
    reg [6:0]        q_ld_wr_idx;
    reg              q_ld_pending;
    reg [ACT_AW-1:0] q_sram_addr;

    assign sram_rd_en_o   = (state == ST_LOAD_Q) && (q_ld_cnt < dim_beats_i);
    assign sram_rd_addr_o = q_sram_addr;

    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = (state == ST_WAIT_K);
    assign wr_in_strb_o        = 16'hFFFF;

    // DMA command tracking
    reg        rd_sent;
    reg        wr_sent;
    reg [23:0] tot_k_beats;
    reg [23:0] tot_s_beats;

    // K beat & inner micro-sequencer registers
    reg [12:0]  cur_pos;
    reg [6:0]   cur_k_beat;
    reg [127:0] k_beat_r;
    reg         half_r;
    reg [4:0]   m_r;
    reg [4:0]   cur_kh;
    reg [4:0]   cur_c;
    reg [4:0]   kh_base_h;
    reg [6:0]   kh_q_base;
    reg [6:0]   cur_q_base;
    reg         row_last_beat;
    reg [2:0]   drain_cnt;
    reg [1:0]   push_idx;

    wire [6:0] q_rd_idx   = cur_q_base + {2'd0, cur_c};
    wire [63:0] q_rd_val  = q_rd_idx[0] ? q_odd[q_rd_idx[6:1]] : q_even[q_rd_idx[6:1]];
    wire [63:0] k_rd_val  = half_r ? k_beat_r[127:64] : k_beat_r[63:0];
    wire [3:0]  cur_h     = kh_base_h[3:0] + m_r[3:0];

    // 4-stage pipelined 8-lane int8 dot product (balances adder tree for 81.25 MHz)
    //   s1: 8 x (8x8) signed products
    //   s2: 2 x balanced 4-way sums (signed 18-bit)
    //   s3: final 8-way sum (signed 19-bit)
    //   s4: accumulate into score_acc[h_s3]
    reg               v_s1;
    reg [3:0]         h_s1;
    reg signed [15:0] prod_s1 [0:7];

    reg               v_s2;
    reg [3:0]         h_s2;
    reg signed [17:0] sum4_a_s2;
    reg signed [17:0] sum4_b_s2;

    reg               v_s3;
    reg [3:0]         h_s3;
    reg signed [18:0] sum8_s3;

    // Combinational pack of 4 score words for beat push_idx (scalar refs avoid @* array warnings)
    wire [31:0] sa_0  = (5'd0  < num_heads_i) ? score_acc[0]  : 32'd0;
    wire [31:0] sa_1  = (5'd1  < num_heads_i) ? score_acc[1]  : 32'd0;
    wire [31:0] sa_2  = (5'd2  < num_heads_i) ? score_acc[2]  : 32'd0;
    wire [31:0] sa_3  = (5'd3  < num_heads_i) ? score_acc[3]  : 32'd0;
    wire [31:0] sa_4  = (5'd4  < num_heads_i) ? score_acc[4]  : 32'd0;
    wire [31:0] sa_5  = (5'd5  < num_heads_i) ? score_acc[5]  : 32'd0;
    wire [31:0] sa_6  = (5'd6  < num_heads_i) ? score_acc[6]  : 32'd0;
    wire [31:0] sa_7  = (5'd7  < num_heads_i) ? score_acc[7]  : 32'd0;
    wire [31:0] sa_8  = (5'd8  < num_heads_i) ? score_acc[8]  : 32'd0;
    wire [31:0] sa_9  = (5'd9  < num_heads_i) ? score_acc[9]  : 32'd0;
    wire [31:0] sa_10 = (5'd10 < num_heads_i) ? score_acc[10] : 32'd0;
    wire [31:0] sa_11 = (5'd11 < num_heads_i) ? score_acc[11] : 32'd0;
    wire [31:0] sa_12 = (5'd12 < num_heads_i) ? score_acc[12] : 32'd0;
    wire [31:0] sa_13 = (5'd13 < num_heads_i) ? score_acc[13] : 32'd0;
    wire [31:0] sa_14 = (5'd14 < num_heads_i) ? score_acc[14] : 32'd0;
    wire [31:0] sa_15 = (5'd15 < num_heads_i) ? score_acc[15] : 32'd0;

    wire [127:0] push_beat_data =
        (push_idx == 2'd0) ? {sa_3,  sa_2,  sa_1,  sa_0}  :
        (push_idx == 2'd1) ? {sa_7,  sa_6,  sa_5,  sa_4}  :
        (push_idx == 2'd2) ? {sa_11, sa_10, sa_9,  sa_8}  :
                             {sa_15, sa_14, sa_13, sa_12};

    integer i;
    reg signed [7:0] qa, kb;
    reg signed [15:0] mul8;

    always @(posedge clk) begin
        if (!rst_n) begin
            state                <= ST_IDLE;
            done_o               <= 1'b0;
            err_o                <= 1'b0;
            rd_cmd_valid_o       <= 1'b0;
            rd_cmd_addr_o        <= 32'd0;
            rd_cmd_row_beats_o   <= 24'd0;
            wr_cmd_valid_o       <= 1'b0;
            wr_cmd_addr_o        <= 32'd0;
            wr_cmd_total_beats_o <= 24'd0;
            wr_in_valid_o        <= 1'b0;
            wr_in_data_o         <= 128'd0;
            q_ld_cnt             <= 7'd0;
            q_ld_wr_idx          <= 7'd0;
            q_ld_pending         <= 1'b0;
            q_sram_addr          <= {ACT_AW{1'b0}};
            rd_sent              <= 1'b0;
            wr_sent              <= 1'b0;
            tot_k_beats          <= 24'd0;
            tot_s_beats          <= 24'd0;
            cur_pos              <= 13'd0;
            cur_k_beat           <= 7'd0;
            k_beat_r             <= 128'd0;
            half_r               <= 1'b0;
            m_r                  <= 5'd0;
            cur_kh               <= 5'd0;
            cur_c                <= 5'd0;
            kh_base_h            <= 5'd0;
            kh_q_base            <= 7'd0;
            cur_q_base           <= 7'd0;
            row_last_beat        <= 1'b0;
            drain_cnt            <= 3'd0;
            push_idx             <= 2'd0;
            v_s1                 <= 1'b0;
            h_s1                 <= 4'd0;
            v_s2                 <= 1'b0;
            h_s2                 <= 4'd0;
            sum4_a_s2            <= 18'sd0;
            sum4_b_s2            <= 18'sd0;
            v_s3                 <= 1'b0;
            h_s3                 <= 4'd0;
            sum8_s3              <= 19'sd0;
            for (i = 0; i < 8; i = i + 1) begin
                prod_s1[i] <= 16'sd0;
            end
            for (i = 0; i < 16; i = i + 1) begin
                score_acc[i] <= 32'sd0;
            end
        end else begin
            done_o        <= 1'b0;
            v_s1          <= 1'b0;
            v_s2          <= v_s1;
            h_s2          <= h_s1;
            v_s3          <= v_s2;
            h_s3          <= h_s2;

            // Stage 2: balanced 4-way partial sums
            if (v_s1) begin
                sum4_a_s2 <= ($signed({{2{prod_s1[0][15]}}, prod_s1[0]}) + $signed({{2{prod_s1[1][15]}}, prod_s1[1]})) +
                             ($signed({{2{prod_s1[2][15]}}, prod_s1[2]}) + $signed({{2{prod_s1[3][15]}}, prod_s1[3]}));
                sum4_b_s2 <= ($signed({{2{prod_s1[4][15]}}, prod_s1[4]}) + $signed({{2{prod_s1[5][15]}}, prod_s1[5]})) +
                             ($signed({{2{prod_s1[6][15]}}, prod_s1[6]}) + $signed({{2{prod_s1[7][15]}}, prod_s1[7]}));
            end

            // Stage 3: combine two 4-way sums into 8-lane dot sum
            if (v_s2) begin
                sum8_s3 <= $signed({sum4_a_s2[17], sum4_a_s2}) + $signed({sum4_b_s2[17], sum4_b_s2});
            end

            // Stage 4: accumulate 8-lane dot sum into score_acc[h_s3]
            if (v_s3) begin
                score_acc[h_s3] <= score_acc[h_s3] + {{13{sum8_s3[18]}}, sum8_s3};
            end

            case (state)
                ST_IDLE: begin
                    rd_cmd_valid_o <= 1'b0;
                    wr_cmd_valid_o <= 1'b0;
                    wr_in_valid_o  <= 1'b0;
                    rd_sent        <= 1'b0;
                    wr_sent        <= 1'b0;

                    if (start_i) begin
                        err_o        <= 1'b0;
                        q_ld_cnt     <= 7'd0;
                        q_ld_wr_idx  <= 7'd0;
                        q_ld_pending <= 1'b0;
                        q_sram_addr  <= q_act_i[ACT_AW+3:4];
                        tot_k_beats  <= block_len_i * kv_row_beats_i;
                        tot_s_beats  <= block_len_i * score_row_beats_i;
                        cur_pos      <= 13'd0;
                        cur_k_beat   <= 7'd0;
                        cur_kh       <= 5'd0;
                        cur_c        <= 5'd0;
                        kh_base_h    <= 5'd0;
                        kh_q_base    <= 7'd0;
                        cur_q_base   <= 7'd0;
                        for (i = 0; i < 16; i = i + 1) begin
                            score_acc[i] <= 32'sd0;
                        end
                        state <= ST_LOAD_Q;
                    end
                end

                ST_LOAD_Q: begin
                    if (q_ld_pending) begin
                        q_even[q_ld_wr_idx[5:0]] <= sram_rd_data_i[63:0];
                        q_odd[q_ld_wr_idx[5:0]]  <= sram_rd_data_i[127:64];
                        q_ld_wr_idx              <= q_ld_wr_idx + 7'd1;
                    end

                    if (q_ld_cnt < dim_beats_i) begin
                        q_ld_pending <= 1'b1;
                        q_ld_cnt     <= q_ld_cnt + 7'd1;
                        q_sram_addr  <= q_sram_addr + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        q_ld_pending <= 1'b0;
                        if (!q_ld_pending) begin
                            state <= ST_ISSUE_DMA;
                        end
                    end
                end

                ST_ISSUE_DMA: begin
                    if (!rd_sent) begin
                        if (!rd_cmd_valid_o) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= keys_ddr_i;
                            rd_cmd_row_beats_o <= tot_k_beats;
                        end else if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o <= 1'b0;
                            rd_sent        <= 1'b1;
                        end
                    end
                    if (!wr_sent) begin
                        if (!wr_cmd_valid_o) begin
                            wr_cmd_valid_o       <= 1'b1;
                            wr_cmd_addr_o        <= scores_ddr_i;
                            wr_cmd_total_beats_o <= tot_s_beats;
                        end else if (wr_cmd_ready_i) begin
                            wr_cmd_valid_o <= 1'b0;
                            wr_sent        <= 1'b1;
                        end
                    end

                    if ((rd_sent || (rd_cmd_valid_o && rd_cmd_ready_i)) &&
                        (wr_sent || (wr_cmd_valid_o && wr_cmd_ready_i))) begin
                        state <= ST_WAIT_K;
                    end
                end

                ST_WAIT_K: begin
                    if (rd_out_valid_i) begin
                        k_beat_r      <= rd_out_data_i;
                        half_r        <= 1'b0;
                        m_r           <= 5'd0;
                        cur_q_base    <= kh_q_base;
                        row_last_beat <= (cur_k_beat + 7'd1 >= kv_row_beats_i);
                        state         <= ST_PROC_K;
                    end
                end

                ST_PROC_K: begin
                    // Stage 1: launch 8-lane int8 dot product for (cur_h, cur_c, half_r)
                    v_s1 <= 1'b1;
                    h_s1 <= cur_h;
                    for (i = 0; i < 8; i = i + 1) begin
                        qa   = q_rd_val[8*i +: 8];
                        kb   = k_rd_val[8*i +: 8];
                        mul8 = qa * kb;
                        prod_s1[i] <= mul8;
                    end

                    // Advance (m, half, cur_c, cur_kh)
                    if (m_r + 5'd1 < kv_mul_i) begin
                        m_r        <= m_r + 5'd1;
                        cur_q_base <= cur_q_base + {2'd0, chunks_per_head_i};
                    end else begin
                        m_r <= 5'd0;
                        // Advance chunk index (cur_kh, cur_c)
                        if (cur_c + 5'd1 >= chunks_per_head_i) begin
                            cur_c <= 5'd0;
                            if (cur_kh + 5'd1 >= num_kv_heads_i) begin
                                cur_kh     <= 5'd0;
                                kh_base_h  <= 5'd0;
                                kh_q_base  <= 7'd0;
                                cur_q_base <= 7'd0;
                            end else begin
                                cur_kh     <= cur_kh + 5'd1;
                                kh_base_h  <= kh_base_h + kv_mul_i;
                                kh_q_base  <= kh_q_base + q_stride_chunks_i[6:0];
                                cur_q_base <= kh_q_base + q_stride_chunks_i[6:0];
                            end
                        end else begin
                            cur_c      <= cur_c + 5'd1;
                            cur_q_base <= kh_q_base;
                        end

                        if (!half_r) begin
                            half_r <= 1'b1;
                        end else begin
                            half_r <= 1'b0;
                            if (row_last_beat) begin
                                cur_k_beat <= 7'd0;
                                drain_cnt  <= 3'd3;
                                state      <= ST_ROW_DRAIN;
                            end else begin
                                cur_k_beat <= cur_k_beat + 7'd1;
                                state      <= ST_WAIT_K;
                            end
                        end
                    end
                end

                ST_ROW_DRAIN: begin
                    if (drain_cnt == 3'd0) begin
                        push_idx      <= 2'd0;
                        wr_in_valid_o <= 1'b0;
                        state         <= ST_PUSH_SCORES;
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                ST_PUSH_SCORES: begin
                    if (!wr_in_valid_o) begin
                        wr_in_valid_o <= 1'b1;
                        wr_in_data_o  <= push_beat_data;
                    end else if (wr_in_ready_i) begin
                        if ({1'b0, push_idx} + 3'd1 >= score_row_beats_i) begin
                            wr_in_valid_o <= 1'b0;
                            for (i = 0; i < 16; i = i + 1) begin
                                score_acc[i] <= 32'sd0;
                            end
                            if (cur_pos + 13'd1 >= block_len_i) begin
                                state <= ST_WAIT_DMA;
                            end else begin
                                cur_pos <= cur_pos + 13'd1;
                                state   <= ST_WAIT_K;
                            end
                        end else begin
                            push_idx <= push_idx + 2'd1;
                            // Wait one cycle so push_beat_data reflects updated push_idx
                            wr_in_valid_o <= 1'b0;
                        end
                    end
                end

                ST_WAIT_DMA: begin
                    if (!rd_busy_i && !wr_busy_i) begin
                        err_o  <= rd_err_i || wr_err_i;
                        done_o <= 1'b1;
                        state  <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
