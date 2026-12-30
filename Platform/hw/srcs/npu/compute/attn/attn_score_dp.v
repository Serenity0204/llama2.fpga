`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Attention score datapath (ATTN_SCORES, op 0):
//   - Preloads Q (up to 1024 B) from act_sram into even/odd 64-bit Q buffers
//   - Streams K rows (blockLen * kvDim bytes) from DDR via axi_rd_dma
//   - Supports MHA (kvMul=1) and GQA (kvMul=1..16), headSize=8..128 (mult of 8)
//   - Streams int32 scores (padded to multiple of 4 per position) to axi_wr_dma
//////////////////////////////////////////////////////////////////////////////////

module attn_score_dp #(
    parameter integer ACT_AW = 12
) (
    input  wire              clk,
    input  wire              rst_n,

    input  wire              start_i,
    input  wire [31:0]       keys_ddr_i,
    input  wire [31:0]       scores_ddr_i,
    input  wire [16:0]       q_act_i,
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

    // Even/odd 64-bit Q buffers (synchronous registered read for 150 MHz+)
    (* ram_style = "block" *) reg [63:0] q_even [0:63];
    (* ram_style = "block" *) reg [63:0] q_odd  [0:63];
    reg [63:0] q_even_q, q_odd_q;

    // Score accumulators (16 heads, 4 banks x 4 entries in distributed RAM, split low/high 16b)
    // Eliminates 16:1 MUXF7, 512-FF clear fanout from wr_in_ready_i/score_row_beats_i, and saves ~500 FFs.
    (* ram_style = "distributed" *) reg [15:0]        sa_lo0 [0:3];
    (* ram_style = "distributed" *) reg [15:0]        sa_lo1 [0:3];
    (* ram_style = "distributed" *) reg [15:0]        sa_lo2 [0:3];
    (* ram_style = "distributed" *) reg [15:0]        sa_lo3 [0:3];
    (* ram_style = "distributed" *) reg signed [15:0] sa_hi0 [0:3];
    (* ram_style = "distributed" *) reg signed [15:0] sa_hi1 [0:3];
    (* ram_style = "distributed" *) reg signed [15:0] sa_hi2 [0:3];
    (* ram_style = "distributed" *) reg signed [15:0] sa_hi3 [0:3];

    // Preload Q state (registered active flag + 1-cycle BRAM capture breaks BRAM->BRAM)
    reg [6:0]        q_ld_cnt;
    reg [6:0]        q_ld_wr_idx;
    reg              q_ld_active_r;
    reg              q_ld_pending;
    reg              q_ld_pending2;
    reg [127:0]      q_sram_cap_r;
    reg [ACT_AW-1:0] q_sram_addr;

    assign sram_rd_en_o   = (state == ST_LOAD_Q) && q_ld_active_r;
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
    wire [63:0] k_rd_val  = half_r ? k_beat_r[127:64] : k_beat_r[63:0];
    wire [3:0]  cur_h     = kh_base_h[3:0] + m_r[3:0];

    // 5-stage pipelined 8-lane int8 dot product (registers Q BRAM read before multiply)
    //   s0: sync Q BRAM read + register K slice
    //   s0b: isolate BRAM mux into q_val_s0b FF
    //   s1: 8 x (8x8) signed products
    //   s2: 2 x balanced 4-way sums (signed 18-bit)
    //   s3: final 8-way sum (signed 19-bit)
    //   s4: accumulate into score_acc[h_s3]
    reg        v_s0;
    reg [3:0]  h_s0;
    reg        first_s0;
    reg        qodd_s0;
    reg [63:0] k_val_s0;

    reg        v_s0b;
    reg [3:0]  h_s0b;
    reg        first_s0b;
    reg [63:0] q_val_s0b;
    reg [63:0] k_val_s0b;

    reg               v_s1;
    reg [3:0]         h_s1;
    reg               first_s1;
    reg signed [15:0] prod_s1 [0:7];

    reg               v_s2;
    reg [3:0]         h_s2;
    reg               first_s2;
    reg signed [17:0] sum4_a_s2;
    reg signed [17:0] sum4_b_s2;

    (* max_fanout = 4 *) reg        v_s3;
    (* max_fanout = 4 *) reg [3:0]  h_s3;
    reg               first_s3;
    reg signed [18:0] sum8_s3;

    (* max_fanout = 4 *) reg        v_s4;
    (* max_fanout = 4 *) reg [3:0]  h_s4;
    reg               first_s4;
    reg signed [3:0]  hi_delta_s4;

    wire [15:0] sa_lo_rd_w =
        (h_s3[1:0] == 2'd0) ? sa_lo0[h_s3[3:2]] :
        (h_s3[1:0] == 2'd1) ? sa_lo1[h_s3[3:2]] :
        (h_s3[1:0] == 2'd2) ? sa_lo2[h_s3[3:2]] :
                              sa_lo3[h_s3[3:2]];
    wire [16:0] acc_lo_sum_w = {1'b0, (first_s3 ? 16'd0 : sa_lo_rd_w)} + {1'b0, sum8_s3[15:0]};
    wire signed [3:0] hi_delta_w = $signed({sum8_s3[18], sum8_s3[18:16]}) + $signed({3'd0, acc_lo_sum_w[16]});

    wire signed [15:0] sa_hi_rd_w =
        (h_s4[1:0] == 2'd0) ? sa_hi0[h_s4[3:2]] :
        (h_s4[1:0] == 2'd1) ? sa_hi1[h_s4[3:2]] :
        (h_s4[1:0] == 2'd2) ? sa_hi2[h_s4[3:2]] :
                              sa_hi3[h_s4[3:2]];
    wire signed [15:0] acc_hi_new_w = (first_s4 ? 16'sd0 : sa_hi_rd_w) + {{12{hi_delta_s4[3]}}, hi_delta_s4};

    always @(posedge clk) begin
        if (v_s3) begin
            case (h_s3[1:0])
                2'd0: sa_lo0[h_s3[3:2]] <= acc_lo_sum_w[15:0];
                2'd1: sa_lo1[h_s3[3:2]] <= acc_lo_sum_w[15:0];
                2'd2: sa_lo2[h_s3[3:2]] <= acc_lo_sum_w[15:0];
                2'd3: sa_lo3[h_s3[3:2]] <= acc_lo_sum_w[15:0];
            endcase
        end
        if (v_s4) begin
            case (h_s4[1:0])
                2'd0: sa_hi0[h_s4[3:2]] <= acc_hi_new_w;
                2'd1: sa_hi1[h_s4[3:2]] <= acc_hi_new_w;
                2'd2: sa_hi2[h_s4[3:2]] <= acc_hi_new_w;
                2'd3: sa_hi3[h_s4[3:2]] <= acc_hi_new_w;
            endcase
        end
    end

    // Direct 4-bank parallel read for push_idx (zero 16:1 mux)
    wire [31:0] sa_p0 = ({1'b0, push_idx, 2'd0} < num_heads_i) ? {sa_hi0[push_idx], sa_lo0[push_idx]} : 32'd0;
    wire [31:0] sa_p1 = ({1'b0, push_idx, 2'd1} < num_heads_i) ? {sa_hi1[push_idx], sa_lo1[push_idx]} : 32'd0;
    wire [31:0] sa_p2 = ({1'b0, push_idx, 2'd2} < num_heads_i) ? {sa_hi2[push_idx], sa_lo2[push_idx]} : 32'd0;
    wire [31:0] sa_p3 = ({1'b0, push_idx, 2'd3} < num_heads_i) ? {sa_hi3[push_idx], sa_lo3[push_idx]} : 32'd0;
    wire [127:0] push_beat_data = {sa_p3, sa_p2, sa_p1, sa_p0};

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
            q_ld_active_r        <= 1'b0;
            q_ld_pending         <= 1'b0;
            q_ld_pending2        <= 1'b0;
            q_sram_cap_r         <= 128'd0;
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
            v_s0                 <= 1'b0;
            h_s0                 <= 4'd0;
            first_s0             <= 1'b0;
            qodd_s0              <= 1'b0;
            k_val_s0             <= 64'd0;
            v_s0b                <= 1'b0;
            h_s0b                <= 4'd0;
            first_s0b            <= 1'b0;
            q_val_s0b            <= 64'd0;
            k_val_s0b            <= 64'd0;
            q_even_q             <= 64'd0;
            q_odd_q              <= 64'd0;
            v_s1                 <= 1'b0;
            h_s1                 <= 4'd0;
            first_s1             <= 1'b0;
            v_s2                 <= 1'b0;
            h_s2                 <= 4'd0;
            first_s2             <= 1'b0;
            sum4_a_s2            <= 18'sd0;
            sum4_b_s2            <= 18'sd0;
            v_s3                 <= 1'b0;
            h_s3                 <= 4'd0;
            first_s3             <= 1'b0;
            sum8_s3              <= 19'sd0;
            v_s4                 <= 1'b0;
            h_s4                 <= 4'd0;
            first_s4             <= 1'b0;
            hi_delta_s4          <= 4'sd0;
            for (i = 0; i < 8; i = i + 1) begin
                prod_s1[i] <= 16'sd0;
            end
        end else begin
            done_o        <= 1'b0;
            q_sram_cap_r  <= sram_rd_data_i;
            v_s0          <= 1'b0;
            v_s0b         <= v_s0;
            h_s0b         <= h_s0;
            first_s0b     <= first_s0;
            v_s1          <= v_s0b;
            h_s1          <= h_s0b;
            first_s1      <= first_s0b;
            v_s2          <= v_s1;
            h_s2          <= h_s1;
            first_s2      <= first_s1;
            v_s3          <= v_s2;
            h_s3          <= h_s2;
            first_s3      <= first_s2;

            // Stage s0 -> s0b: register BRAM mux output before multiplier
            if (v_s0) begin
                q_val_s0b <= qodd_s0 ? q_odd_q : q_even_q;
                k_val_s0b <= k_val_s0;
            end

            // Stage 1: 8-lane signed int8 multiply (pure FF -> mul -> FF)
            if (v_s0b) begin
                for (i = 0; i < 8; i = i + 1) begin
                    qa   = q_val_s0b[8*i +: 8];
                    kb   = k_val_s0b[8*i +: 8];
                    mul8 = qa * kb;
                    prod_s1[i] <= mul8;
                end
            end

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

            // Stage 4: split 32-bit accumulate into two 16-bit stages (distributed RAM write above)
            v_s4     <= v_s3;
            h_s4     <= h_s3;
            first_s4 <= first_s3;
            if (v_s3) begin
                hi_delta_s4 <= hi_delta_w;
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
                        q_ld_cnt      <= 7'd0;
                        q_ld_wr_idx   <= 7'd0;
                        q_ld_active_r <= (dim_beats_i != 7'd0);
                        q_ld_pending  <= 1'b0;
                        q_ld_pending2 <= 1'b0;
                        q_sram_addr   <= q_act_i[ACT_AW+3:4];
                        tot_k_beats  <= block_len_i * kv_row_beats_i;
                        tot_s_beats  <= block_len_i * score_row_beats_i;
                        cur_pos      <= 13'd0;
                        cur_k_beat   <= 7'd0;
                        cur_kh       <= 5'd0;
                        cur_c        <= 5'd0;
                        kh_base_h    <= 5'd0;
                        kh_q_base    <= 7'd0;
                        cur_q_base   <= 7'd0;
                        state        <= ST_LOAD_Q;
                    end
                end

                ST_LOAD_Q: begin
                    if (q_ld_pending2) begin
                        q_even[q_ld_wr_idx[5:0]] <= q_sram_cap_r[63:0];
                        q_odd[q_ld_wr_idx[5:0]]  <= q_sram_cap_r[127:64];
                        q_ld_wr_idx              <= q_ld_wr_idx + 7'd1;
                    end
                    q_ld_pending2 <= q_ld_pending;

                    if (q_ld_active_r) begin
                        q_ld_pending  <= 1'b1;
                        q_ld_cnt      <= q_ld_cnt + 7'd1;
                        q_ld_active_r <= (q_ld_cnt + 7'd1 < dim_beats_i);
                        q_sram_addr   <= q_sram_addr + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        q_ld_pending <= 1'b0;
                        if (!q_ld_pending && !q_ld_pending2) begin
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
                    // Stage 0: issue synchronous Q BRAM read + register K slice
                    v_s0     <= 1'b1;
                    h_s0     <= cur_h;
                    first_s0 <= (cur_c == 5'd0);
                    qodd_s0  <= q_rd_idx[0];
                    k_val_s0 <= k_rd_val;
                    q_even_q <= q_even[q_rd_idx[6:1]];
                    q_odd_q  <= q_odd[q_rd_idx[6:1]];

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
                                drain_cnt  <= 3'd6;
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
