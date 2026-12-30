`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Attention value datapath (ATTN_VALUES, op 1):
//   - Local 4 KiB (256 x 128-bit) acc_sram (1024 int32 accumulators)
//   - Supports accumulate=0 (zero init) and accumulate=1 (init from act_sram)
//   - Reads Q15 int32 probs per position from act_sram into 16 registers
//   - Streams V rows from DDR, computes acc[h][i] += probs[t][h] * V[t][kh][i]
//   - Flushes final int32 accumulators back to act_sram[acc_act]
//////////////////////////////////////////////////////////////////////////////////

module attn_value_dp #(
    parameter integer ACT_AW = 12
) (
    input  wire              clk,
    input  wire              rst_n,

    input  wire              start_i,
    input  wire [31:0]       values_ddr_i,
    input  wire              accumulate_i,
    input  wire [16:0]       probs_act_i,
    input  wire [16:0]       acc_act_i,
    input  wire [12:0]       block_len_i,
    input  wire [4:0]        kv_mul_i,
    input  wire [4:0]        num_kv_heads_i,
    input  wire [4:0]        chunks_per_head_i,
    input  wire [6:0]        kv_row_beats_i,
    input  wire [8:0]        dim_words_i,
    input  wire [2:0]        score_row_beats_i,
    input  wire [7:0]        q_stride_chunks_i,

    output reg               done_o,
    output reg               err_o,

    // act_sram interface
    output reg               sram_wr_en_o,
    output reg  [ACT_AW-1:0] sram_wr_addr_o,
    output reg  [127:0]      sram_wr_data_o,
    output wire [15:0]       sram_wr_strb_o,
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
    input  wire              rd_err_i
);

    localparam [3:0] ST_IDLE       = 4'd0;
    localparam [3:0] ST_INIT_ZERO  = 4'd1;
    localparam [3:0] ST_INIT_LOAD  = 4'd2;
    localparam [3:0] ST_ISSUE_RD   = 4'd3;
    localparam [3:0] ST_LOAD_PROBS = 4'd4;
    localparam [3:0] ST_WAIT_V     = 4'd5;
    localparam [3:0] ST_PROC_V     = 4'd6;
    localparam [3:0] ST_V_DRAIN    = 4'd7;
    localparam [3:0] ST_FLUSH      = 4'd8;
    localparam [3:0] ST_WAIT_DMA   = 4'd9;

    reg [3:0] state;

    // Local 4 KiB accumulator SRAM (256 x 128-bit = 1024 int32)
    (* ram_style = "block" *) reg [127:0] acc_mem [0:255];
    reg [127:0] acc_rd_q;

    reg         acc_wr_en;
    reg [7:0]   acc_wr_addr;
    reg [127:0] acc_wr_data;
    reg         acc_rd_en;
    reg [7:0]   acc_rd_addr;

    always @(posedge clk) begin
        if (acc_wr_en) begin
            acc_mem[acc_wr_addr] <= acc_wr_data;
        end
        if (acc_rd_en) begin
            acc_rd_q <= acc_mem[acc_rd_addr];
        end
    end

    // Q15 probs buffer for current position t (up to 16 heads)
    reg signed [31:0] p_reg [0:15];

    // Counters & registers
    reg [8:0]        init_cnt;
    reg [8:0]        init_wr_idx;
    reg              init_pending;
    reg              init_pending2;
    reg [127:0]      init_sram_cap_r;
    reg [ACT_AW-1:0] act_rd_addr_r;
    reg [ACT_AW-1:0] act_wr_addr_r;
    reg [ACT_AW-1:0] probs_base_r;

    reg [2:0]        pr_cnt;
    reg [1:0]        pr_wr_idx;
    reg              pr_pending;
    reg              pr_pending2;

    reg [23:0]       tot_v_beats;
    reg [12:0]       cur_pos;
    reg [12:0]       block_len_m1_r;
    reg              cur_pos_last_r;
    reg [6:0]        cur_v_beat;
    reg [127:0]      v_beat_r;
    reg [1:0]        sub_r;
    reg [4:0]        m_r;
    reg [4:0]        cur_kh;
    reg [4:0]        cur_c;
    reg [4:0]        kh_base_h;
    reg [6:0]        kh_q_base;
    reg [6:0]        cur_q_base;
    reg              row_last_beat;
    reg [2:0]        drain_cnt;

    assign sram_wr_strb_o      = 16'hFFFF;
    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = (state == ST_WAIT_V);

    // Registered enable flag eliminates cfg_dim_words_o -> comparator -> act_sram/ENBWREN path
    reg init_rd_active_r;
    wire init_rd_en  = (state == ST_INIT_LOAD)  && init_rd_active_r;
    wire prob_rd_en  = (state == ST_LOAD_PROBS) && ({1'b0, pr_cnt} < {1'b0, score_row_beats_i});
    assign sram_rd_en_o   = init_rd_en || prob_rd_en;
    assign sram_rd_addr_o = act_rd_addr_r;

    wire [3:0]  cur_h     = kh_base_h[3:0] + m_r[3:0];
    wire [6:0]  q_idx     = cur_q_base + {2'd0, cur_c};
    wire [7:0]  proc_addr = {q_idx, sub_r[0]};
    wire [31:0] cur_v4    = v_beat_r[32*sub_r +: 32];

    // 5-stage RMW pipeline (s0b isolates 16:1 p_reg mux from DSP AREG;
    // s3 registers acc_s2 + prod_s2 before acc_mem BRAM DIADI):
    //   s0  (issue acc_mem read in ST_PROC_V, capture p_reg[cur_h] -> prob_s0b)
    //   s0b (register prob_s0b/v4_s0b/waddr_s0b before DSP inputs)
    //   s1  (acc_rd_q valid, compute 4 x 32x8 signed products)
    //   s2  (add acc_s2 + prod_s2 -> sum_s3)
    //   s3  (write sum_s3 directly into acc_mem)
    reg               v_s0b;
    reg [7:0]         waddr_s0b;
    reg signed [31:0] prob_s0b;
    reg [31:0]        v4_s0b;

    reg               v_s1;
    reg [7:0]         waddr_s1;
    reg signed [31:0] prob_s1;
    reg [31:0]        v4_s1;
    reg [127:0]       acc_s0b;

    reg               v_s2;
    reg [7:0]         waddr_s2;
    reg [127:0]       acc_s2;
    reg [127:0]       prod_s2;

    reg               v_s3;
    reg [7:0]         waddr_s3;
    reg [127:0]       sum_s3;

    // Flush pipeline registers
    reg [8:0] fl_cnt;
    reg       fl_rd_active_r;
    reg       fl_pending;

    // Mux acc_mem read/write ports cleanly across states
    always @(*) begin
        acc_rd_en   = 1'b0;
        acc_rd_addr = 8'd0;
        acc_wr_en   = 1'b0;
        acc_wr_addr = 8'd0;
        acc_wr_data = 128'd0;

        if (state == ST_INIT_ZERO) begin
            acc_wr_en   = 1'b1;
            acc_wr_addr = init_cnt[7:0];
            acc_wr_data = 128'd0;
        end else if (state == ST_INIT_LOAD && init_pending2) begin
            acc_wr_en   = 1'b1;
            acc_wr_addr = init_wr_idx[7:0];
            acc_wr_data = init_sram_cap_r;
        end else if (state == ST_PROC_V) begin
            acc_rd_en   = 1'b1;
            acc_rd_addr = proc_addr;
        end else if (state == ST_FLUSH && fl_rd_active_r) begin
            acc_rd_en   = 1'b1;
            acc_rd_addr = fl_cnt[7:0];
        end

        // Writeback stage has priority during ST_PROC_V / ST_V_DRAIN
        if (v_s3) begin
            acc_wr_en   = 1'b1;
            acc_wr_addr = waddr_s3;
            acc_wr_data = sum_s3;
        end
    end

    integer i;
    reg signed [7:0]  v_byte_s;
    reg signed [39:0] mul_tmp;

    always @(posedge clk) begin
        if (!rst_n) begin
            state              <= ST_IDLE;
            done_o             <= 1'b0;
            err_o              <= 1'b0;
            sram_wr_en_o       <= 1'b0;
            sram_wr_addr_o     <= {ACT_AW{1'b0}};
            sram_wr_data_o     <= 128'd0;
            rd_cmd_valid_o     <= 1'b0;
            rd_cmd_addr_o      <= 32'd0;
            rd_cmd_row_beats_o <= 24'd0;
            init_cnt           <= 9'd0;
            init_rd_active_r   <= 1'b0;
            init_wr_idx        <= 9'd0;
            init_pending       <= 1'b0;
            init_pending2      <= 1'b0;
            init_sram_cap_r    <= 128'd0;
            act_rd_addr_r      <= {ACT_AW{1'b0}};
            act_wr_addr_r      <= {ACT_AW{1'b0}};
            probs_base_r       <= {ACT_AW{1'b0}};
            pr_cnt             <= 3'd0;
            pr_wr_idx          <= 2'd0;
            pr_pending         <= 1'b0;
            pr_pending2        <= 1'b0;
            tot_v_beats        <= 24'd0;
            cur_pos            <= 13'd0;
            block_len_m1_r     <= 13'd0;
            cur_pos_last_r     <= 1'b0;
            cur_v_beat         <= 7'd0;
            v_beat_r           <= 128'd0;
            sub_r              <= 2'd0;
            m_r                <= 5'd0;
            cur_kh             <= 5'd0;
            cur_c              <= 5'd0;
            kh_base_h          <= 5'd0;
            kh_q_base          <= 7'd0;
            cur_q_base         <= 7'd0;
            row_last_beat      <= 1'b0;
            drain_cnt          <= 3'd0;
            v_s0b              <= 1'b0;
            waddr_s0b          <= 8'd0;
            prob_s0b           <= 32'sd0;
            v4_s0b             <= 32'd0;
            v_s1               <= 1'b0;
            waddr_s1           <= 8'd0;
            prob_s1            <= 32'sd0;
            v4_s1              <= 32'd0;
            acc_s0b            <= 128'd0;
            v_s2               <= 1'b0;
            waddr_s2           <= 8'd0;
            acc_s2             <= 128'd0;
            v_s3               <= 1'b0;
            waddr_s3           <= 8'd0;
            sum_s3             <= 128'd0;
            fl_cnt             <= 9'd0;
            fl_rd_active_r     <= 1'b0;
            fl_pending         <= 1'b0;
            prod_s2            <= 128'd0;
            for (i = 0; i < 16; i = i + 1) begin
                p_reg[i] <= 32'sd0;
            end
        end else begin
            done_o          <= 1'b0;
            sram_wr_en_o    <= 1'b0;
            init_sram_cap_r <= sram_rd_data_i;
            v_s0b           <= 1'b0;
            v_s1            <= v_s0b;
            waddr_s1        <= waddr_s0b;
            prob_s1         <= prob_s0b;
            v4_s1           <= v4_s0b;
            acc_s0b         <= acc_rd_q;
            v_s2            <= 1'b0;
            v_s3            <= 1'b0;

            // Advance pipeline s1 -> s2 (4 x 32x8 signed multiplies)
            if (v_s1) begin
                v_s2     <= 1'b1;
                waddr_s2 <= waddr_s1;
                acc_s2   <= acc_s0b;
                for (i = 0; i < 4; i = i + 1) begin
                    v_byte_s               = v4_s1[8*i +: 8];
                    mul_tmp                = prob_s1 * v_byte_s;
                    prod_s2[32*i +: 32]   <= mul_tmp[31:0];
                end
            end

            // Advance pipeline s2 -> s3 (registered 32b accumulate before BRAM write)
            if (v_s2) begin
                v_s3     <= 1'b1;
                waddr_s3 <= waddr_s2;
                sum_s3   <= {
                    $signed(acc_s2[127:96]) + $signed(prod_s2[127:96]),
                    $signed(acc_s2[95:64])  + $signed(prod_s2[95:64]),
                    $signed(acc_s2[63:32])  + $signed(prod_s2[63:32]),
                    $signed(acc_s2[31:0])   + $signed(prod_s2[31:0])
                };
            end

            case (state)
                ST_IDLE: begin
                    rd_cmd_valid_o <= 1'b0;
                    if (start_i) begin
                        err_o         <= 1'b0;
                        init_cnt         <= 9'd0;
                        init_rd_active_r <= accumulate_i && (dim_words_i != 9'd0);
                        init_wr_idx      <= 9'd0;
                        init_pending     <= 1'b0;
                        init_pending2    <= 1'b0;
                        act_rd_addr_r    <= acc_act_i[ACT_AW+3:4];
                        probs_base_r     <= probs_act_i[ACT_AW+3:4];
                        tot_v_beats      <= block_len_i * kv_row_beats_i;
                        cur_pos          <= 13'd0;
                        block_len_m1_r   <= block_len_i - 13'd1;
                        cur_pos_last_r   <= (block_len_i <= 13'd1);
                        cur_v_beat       <= 7'd0;
                        cur_kh           <= 5'd0;
                        cur_c            <= 5'd0;
                        kh_base_h        <= 5'd0;
                        kh_q_base        <= 7'd0;
                        cur_q_base       <= 7'd0;
                        state            <= accumulate_i ? ST_INIT_LOAD : ST_INIT_ZERO;
                    end
                end

                ST_INIT_ZERO: begin
                    if (init_cnt + 9'd1 >= dim_words_i) begin
                        init_cnt <= 9'd0;
                        state    <= ST_ISSUE_RD;
                    end else begin
                        init_cnt <= init_cnt + 9'd1;
                    end
                end

                ST_INIT_LOAD: begin
                    if (init_pending2) begin
                        init_wr_idx <= init_wr_idx + 9'd1;
                    end
                    init_pending2 <= init_pending;
                    if (init_rd_active_r) begin
                        init_pending     <= 1'b1;
                        init_cnt         <= init_cnt + 9'd1;
                        init_rd_active_r <= (init_cnt + 9'd1 < dim_words_i);
                        act_rd_addr_r    <= act_rd_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        init_pending <= 1'b0;
                        if (!init_pending && !init_pending2) begin
                            state <= ST_ISSUE_RD;
                        end
                    end
                end

                ST_ISSUE_RD: begin
                    if (!rd_cmd_valid_o) begin
                        rd_cmd_valid_o     <= 1'b1;
                        rd_cmd_addr_o      <= values_ddr_i;
                        rd_cmd_row_beats_o <= tot_v_beats;
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        pr_cnt         <= 3'd0;
                        pr_wr_idx      <= 2'd0;
                        pr_pending     <= 1'b0;
                        pr_pending2    <= 1'b0;
                        act_rd_addr_r  <= probs_base_r;
                        state          <= ST_LOAD_PROBS;
                    end
                end

                ST_LOAD_PROBS: begin
                    if (pr_pending2) begin
                        p_reg[{pr_wr_idx, 2'd0} + 4'd0] <= $signed(init_sram_cap_r[31:0]);
                        p_reg[{pr_wr_idx, 2'd0} + 4'd1] <= $signed(init_sram_cap_r[63:32]);
                        p_reg[{pr_wr_idx, 2'd0} + 4'd2] <= $signed(init_sram_cap_r[95:64]);
                        p_reg[{pr_wr_idx, 2'd0} + 4'd3] <= $signed(init_sram_cap_r[127:96]);
                        pr_wr_idx <= pr_wr_idx + 2'd1;
                    end
                    pr_pending2 <= pr_pending;

                    if ({1'b0, pr_cnt} < {1'b0, score_row_beats_i}) begin
                        pr_pending    <= 1'b1;
                        pr_cnt        <= pr_cnt + 3'd1;
                        act_rd_addr_r <= act_rd_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        pr_pending <= 1'b0;
                        if (!pr_pending && !pr_pending2) begin
                            probs_base_r <= probs_base_r + {{(ACT_AW-3){1'b0}}, score_row_beats_i};
                            state        <= ST_WAIT_V;
                        end
                    end
                end

                ST_WAIT_V: begin
                    if (rd_out_valid_i) begin
                        v_beat_r      <= rd_out_data_i;
                        sub_r         <= 2'd0;
                        m_r           <= 5'd0;
                        cur_q_base    <= kh_q_base;
                        row_last_beat <= (cur_v_beat + 7'd1 >= kv_row_beats_i);
                        state         <= ST_PROC_V;
                    end
                end

                ST_PROC_V: begin
                    // Launch s0 -> s0b (acc_mem read is driven combinationally above)
                    v_s0b     <= 1'b1;
                    waddr_s0b <= proc_addr;
                    prob_s0b  <= p_reg[cur_h];
                    v4_s0b    <= cur_v4;

                    if (m_r + 5'd1 < kv_mul_i) begin
                        m_r        <= m_r + 5'd1;
                        cur_q_base <= cur_q_base + {2'd0, chunks_per_head_i};
                    end else begin
                        m_r        <= 5'd0;
                        cur_q_base <= kh_q_base;

                        if (sub_r == 2'd1 || sub_r == 2'd3) begin
                            // Finished both 4-byte halves of current 8-byte chunk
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
                                cur_c <= cur_c + 5'd1;
                            end
                        end

                        if (sub_r == 2'd3) begin
                            sub_r <= 2'd0;
                            if (row_last_beat) begin
                                cur_v_beat <= 7'd0;
                                drain_cnt  <= 3'd4;
                                state      <= ST_V_DRAIN;
                            end else begin
                                cur_v_beat <= cur_v_beat + 7'd1;
                                state      <= ST_WAIT_V;
                            end
                        end else begin
                            sub_r <= sub_r + 2'd1;
                        end
                    end
                end

                ST_V_DRAIN: begin
                    if (drain_cnt == 3'd0) begin
                        if (cur_pos_last_r) begin
                            fl_cnt         <= 9'd0;
                            fl_rd_active_r <= (dim_words_i != 9'd0);
                            fl_pending     <= 1'b0;
                            act_wr_addr_r  <= acc_act_i[ACT_AW+3:4];
                            state          <= ST_FLUSH;
                        end else begin
                            cur_pos        <= cur_pos + 13'd1;
                            cur_pos_last_r <= (cur_pos + 13'd1 >= block_len_m1_r);
                            pr_cnt         <= 3'd0;
                            pr_wr_idx     <= 2'd0;
                            pr_pending    <= 1'b0;
                            pr_pending2   <= 1'b0;
                            act_rd_addr_r <= probs_base_r;
                            state         <= ST_LOAD_PROBS;
                        end
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                ST_FLUSH: begin
                    if (fl_pending) begin
                        sram_wr_en_o   <= 1'b1;
                        sram_wr_addr_o <= act_wr_addr_r;
                        sram_wr_data_o <= acc_rd_q;
                        act_wr_addr_r  <= act_wr_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end
                    if (fl_rd_active_r) begin
                        fl_pending     <= 1'b1;
                        fl_cnt         <= fl_cnt + 9'd1;
                        fl_rd_active_r <= (fl_cnt + 9'd1 < dim_words_i);
                    end else begin
                        fl_pending <= 1'b0;
                        if (!fl_pending) begin
                            state <= ST_WAIT_DMA;
                        end
                    end
                end

                ST_WAIT_DMA: begin
                    if (!rd_busy_i) begin
                        err_o  <= rd_err_i;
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
