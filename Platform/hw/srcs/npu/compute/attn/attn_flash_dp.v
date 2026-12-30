`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Fused Online-Softmax FlashAttention datapath (ATTN_FLASH, funct3=6, op=2).
//
// Features:
//   - Block-tiled FlashAttention (TILE_LEN = 64 positions per tile)
//   - All large buffers in Block RAM:
//       * exp_lut    : 1024 x 16b (cached by exp_lut_ddr, invalidated on rst/err)
//       * q_even/odd : 2 x 64 x 64b (synchronous BRAM read)
//       * score_tile : 1024 x 32b (64 pos x 16 heads)
//       * p_tile     : 1024 x 16b (64 pos x 16 heads)
//       * acc_b0..b3 : 4 x 256 x 40b (exact 40-bit signed accumulators, 1024 elems)
//   - Balanced 4-stage K-pass dot-product & 2-stage V-pass RMW using DSP48E1
//   - Shared 1x DSP48E1 (25x18) sequential MAC for rescale & finalize
//   - Shared 1x requant_pipe (5-cycle bit-exact) for scoreRq & attendRq
//   - 48-cycle exact restoring unsigned divider for inv_l = (1 << 47) / l_reg[h]
//   - Read-only DMA (never writes DDR); persistent m/l/acc across multi-block calls
//////////////////////////////////////////////////////////////////////////////////

module attn_flash_dp #(
    parameter integer ACT_AW = 12
) (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               start_i,
    input  wire [31:0]        keys_ddr_i,
    input  wire [31:0]        values_ddr_i,
    input  wire [31:0]        exp_lut_ddr_i,
    input  wire [15:0]        q_act_i,
    input  wire [15:0]        out_act_i,
    input  wire               first_block_i,
    input  wire               last_block_i,
    input  wire [12:0]        block_len_i,
    input  wire [4:0]         kv_mul_i,
    input  wire [4:0]         num_heads_i,
    input  wire [4:0]         num_kv_heads_i,
    input  wire [4:0]         chunks_per_head_i,
    input  wire [6:0]         kv_row_beats_i,
    input  wire [6:0]         dim_beats_i,
    input  wire [8:0]         dim_words_i,
    input  wire [7:0]         q_stride_chunks_i,
    input  wire signed [31:0] score_rq_m_i,
    input  wire [5:0]         score_rq_s_i,
    input  wire signed [31:0] attend_rq_m_i,
    input  wire [5:0]         attend_rq_s_i,

    output reg                done_o,
    output reg                err_o,

    // act_sram interface
    output reg                sram_wr_en_o,
    output reg  [ACT_AW-1:0]  sram_wr_addr_o,
    output reg  [127:0]       sram_wr_data_o,
    output wire [15:0]        sram_wr_strb_o,
    output wire               sram_rd_en_o,
    output wire [ACT_AW-1:0]  sram_rd_addr_o,
    input  wire [127:0]       sram_rd_data_i,

    // Read DMA interface
    output reg                rd_cmd_valid_o,
    input  wire               rd_cmd_ready_i,
    output reg  [31:0]        rd_cmd_addr_o,
    output reg  [23:0]        rd_cmd_row_beats_o,
    output wire [31:0]        rd_cmd_row_stride_o,
    output wire [15:0]        rd_cmd_num_rows_o,
    input  wire               rd_out_valid_i,
    input  wire [127:0]       rd_out_data_i,
    output wire               rd_out_ready_o,
    input  wire               rd_busy_i,
    input  wire               rd_err_i
);

    localparam [5:0] ST_IDLE         = 6'd0;
    localparam [5:0] ST_LOAD_Q       = 6'd1;
    localparam [5:0] ST_EXP_ISSUE    = 6'd2;
    localparam [5:0] ST_EXP_WAIT     = 6'd3;
    localparam [5:0] ST_EXP_DRAIN    = 6'd4;
    localparam [5:0] ST_INIT_ZERO    = 6'd5;
    localparam [5:0] ST_TILE_SETUP   = 6'd6;
    localparam [5:0] ST_TILE_SETUP2  = 6'd32;
    localparam [5:0] ST_K_ISSUE      = 6'd7;
    localparam [5:0] ST_K_WAIT       = 6'd8;
    localparam [5:0] ST_K_PROC       = 6'd9;
    localparam [5:0] ST_K_DRAIN      = 6'd10;
    localparam [5:0] ST_K_STORE      = 6'd11;
    localparam [5:0] ST_K_DMA_WAIT   = 6'd12;
    localparam [5:0] ST_B1_HEAD      = 6'd13;
    localparam [5:0] ST_B1_HEAD2     = 6'd34;
    localparam [5:0] ST_B1_HEAD3     = 6'd35;
    localparam [5:0] ST_B1_ALPHA_RQ  = 6'd14;
    localparam [5:0] ST_B1_ALPHA_RD  = 6'd15;
    localparam [5:0] ST_B1_RESCALE_L = 6'd16;
    localparam [5:0] ST_B1_RESC_RD   = 6'd17;
    localparam [5:0] ST_B1_RESC_CAP  = 6'd37;
    localparam [5:0] ST_B1_RESC_MAC  = 6'd18;
    localparam [5:0] ST_B1_RESC_WR   = 6'd19;
    localparam [5:0] ST_B2_PCOMP     = 6'd20;
    localparam [5:0] ST_V_ISSUE      = 6'd21;
    localparam [5:0] ST_V_LOAD_P     = 6'd22;
    localparam [5:0] ST_V_WAIT       = 6'd23;
    localparam [5:0] ST_V_PROC       = 6'd24;
    localparam [5:0] ST_V_DRAIN      = 6'd25;
    localparam [5:0] ST_V_DMA_WAIT   = 6'd26;
    localparam [5:0] ST_FIN_HEAD     = 6'd27;
    localparam [5:0] ST_FIN_HEAD2    = 6'd36;
    localparam [5:0] ST_FIN_DIV      = 6'd28;
    localparam [5:0] ST_FIN_DIV2     = 6'd33;
    localparam [5:0] ST_FIN_RD       = 6'd29;
    localparam [5:0] ST_FIN_CAP      = 6'd38;
    localparam [5:0] ST_FIN_MAC      = 6'd30;
    localparam [5:0] ST_FIN_DRAIN    = 6'd31;

    reg [5:0] state;
    reg       exp_wr_active;

    assign sram_wr_strb_o      = 16'hFFFF;
    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = ((state == ST_EXP_WAIT) && !exp_wr_active) || (state == ST_K_WAIT) || (state == ST_V_WAIT);

    // ------------------------------------------------------------------------
    // Block RAM buffers
    // ------------------------------------------------------------------------
    (* ram_style = "block" *) reg [15:0] exp_lut    [0:1023];
    (* ram_style = "block" *) reg [63:0] q_even     [0:63];
    (* ram_style = "block" *) reg [63:0] q_odd      [0:63];
    (* ram_style = "block" *) reg [31:0] score_tile [0:1023];
    (* ram_style = "block" *) reg [15:0] p_tile     [0:1023];

    // 4-bank signed 40-bit accumulator memory (256 x 4 x 40b = 1024 elems)
    (* ram_style = "block" *) reg signed [39:0] acc_b0 [0:255];
    (* ram_style = "block" *) reg signed [39:0] acc_b1 [0:255];
    (* ram_style = "block" *) reg signed [39:0] acc_b2 [0:255];
    (* ram_style = "block" *) reg signed [39:0] acc_b3 [0:255];

    reg [15:0] exp_rd_q, exp_rd_q2;
    reg [63:0] q_even_q, q_odd_q;
    reg [31:0] st_rd_q;
    reg [15:0] pt_rd_q;
    reg signed [39:0] acc_rd0_q, acc_rd1_q, acc_rd2_q, acc_rd3_q;

    // Cache tag for exp_lut
    reg        exp_cache_valid;
    reg [31:0] exp_cache_ddr;
    reg        exp_cache_hit_r;

    // Persistent online-softmax state across blocks (l split 16/16 for short carry)
    reg               m_valid [0:15];
    reg signed [31:0] m_reg   [0:15];
    reg        [15:0] l_lo    [0:15];
    reg        [15:0] l_hi    [0:15];

    // Per-tile / per-position small registers
    reg signed [31:0] score_acc [0:15];
    reg signed [31:0] tile_max  [0:15];
    reg        [15:0] p_cur     [0:15];

    // Geometry helpers
    wire [5:0] words_per_head = {chunks_per_head_i, 1'b0}; // head_size / 4 (2..32)
    wire [10:0] dim_elems     = {dim_words_i, 2'b00};      // num_heads * head_size (16..1024)

    // ------------------------------------------------------------------------
    // General counters & registers
    // ------------------------------------------------------------------------
    reg [6:0]  q_ld_cnt;
    reg [6:0]  q_ld_wr_idx;
    reg        q_ld_active_r;
    reg        q_sram_rd_en_r;
    reg        q_ld_pending;
    reg [ACT_AW-1:0] q_sram_addr;

    reg [7:0]  exp_beat_cnt;
    reg [1:0]  exp_wr_sub;
    reg [127:0] exp_beat_r;

    reg [8:0]  init_rem_r;
    reg [1:0]  ks_phase;
    reg signed [31:0] ks_sa_r;
    reg signed [31:0] ks_tm_r;
    reg [15:0]        ks_tm_we_r;
    reg [15:0]        ks_sa_clr_r;
    reg               b1_mvalid_r;
    reg signed [31:0] b1_tmax_r;
    reg signed [31:0] b1_mreg_r;
    reg               b1_gt_r;
    reg signed [31:0] b1_diff_r;

    reg [12:0] tile_start;
    reg [6:0]  cur_tlen;
    reg [6:0]  cur_tlen_m1_r;
    reg [5:0]  words_per_head_m1_r;
    reg        tile_more_r;
    reg [31:0] tile_k_addr;
    reg [31:0] tile_v_addr;
    reg [31:0] tile_kv_bytes;
    reg [23:0] cur_tile_beats;

    reg [6:0]  cur_t;
    reg [6:0]  cur_kv_beat;
    reg [127:0] kv_beat_r;
    reg        half_r;
    reg [1:0]  sub_r;
    reg [4:0]  m_r;
    reg [4:0]  cur_kh;
    reg [4:0]  cur_c;
    reg [4:0]  kh_base_h;
    reg [6:0]  kh_q_base;
    reg [6:0]  cur_q_base;
    reg        row_last_beat;
    reg [2:0]  drain_cnt;
    (* max_fanout = 8 *) reg [4:0]  aux_h;
    reg        aux_pend;
    reg [4:0]  aux_h_d1;

    // Step B1 / Rescale state
    reg [15:0] alpha_r;
    reg [7:0]  head_acc_base;
    reg [5:0]  resc_w;
    reg [1:0]  resc_lane;
    reg signed [39:0] cap_a0, cap_a1, cap_a2, cap_a3;
    reg signed [39:0] resc_new0, resc_new1, resc_new2, resc_new3;
    reg [3:0]  mac_step;

    // Step B2 (P-compute) state (extra BRAM output register stage for st_rd_q & exp_rd_q)
    reg [6:0]  p_t;
    reg [4:0]  p_h;
    reg        p_iss_done;
    reg        p_st_v;
    reg [9:0]  p_st_th;
    reg        p_st_v2;
    reg [9:0]  p_st_th2;
    reg [31:0] p_st_data2;
    reg signed [31:0] p_m_r2;
    reg        p_exp_v;
    reg        p_exp_in_range;
    reg [9:0]  p_exp_th;
    reg        p_exp_v2;
    reg        p_exp_in_range2;
    (* max_fanout = 8 *) reg [9:0] p_exp_th2;
    (* max_fanout = 4 *) reg        p_exp_v3;
    (* max_fanout = 4 *) reg [3:0]  p_exp_h3;
    reg        p_exp_v4;
    reg [3:0]  p_exp_h4;
    reg        p_exp_c4;
    reg [15:0] pt_wr_data_r;
    reg        fin_rq_v_r;
    reg [7:0]  fin_sat_byte_r;
    reg [10:0] p_done_cnt;
    reg [10:0] p_total;
    reg [31:0] fin_l_r;

    // Step D (Finalize) state (2-cycle-per-bit restoring divider)
    reg [47:0] div_num;
    reg [31:0] div_den;
    reg [31:0] div_rem;
    reg [32:0] div_rem_sh_r;
    reg [32:0] div_sub_r;
    reg [47:0] div_q;
    reg [5:0]  div_cnt;
    reg [47:0] inv_l_r;
    reg [5:0]  fin_w;
    reg [1:0]  fin_lane;
    reg [3:0]  fin_byte_cnt;
    reg [127:0] fin_beat_r;
    reg [ACT_AW-1:0] fin_wr_addr;
    reg [10:0] fin_out_cnt;

    assign sram_rd_en_o   = q_sram_rd_en_r;
    assign sram_rd_addr_o = q_sram_addr;

    // ------------------------------------------------------------------------
    // Shared requant_pipe (meta[10] = 1 for Finalize, 0 for P-compute/Alpha)
    // ------------------------------------------------------------------------
    reg               rq_in_valid;
    reg signed [31:0] rq_in_x;
    reg signed [31:0] rq_in_m;
    reg [31:0]        rq_in_s;
    reg [10:0]        rq_in_meta;
    wire              rq_out_valid;
    wire signed [31:0] rq_out_x;
    wire [10:0]       rq_out_meta;

    requant_pipe #(
        .META_W(11)
    ) u_rq (
        .clk    (clk),
        .rst_n  (rst_n),
        .valid_i(rq_in_valid),
        .x_i    (rq_in_x),
        .m_i    (rq_in_m),
        .s_i    (rq_in_s),
        .meta_i (rq_in_meta),
        .valid_o(rq_out_valid),
        .out_o  (rq_out_x),
        .meta_o (rq_out_meta)
    );

    // ------------------------------------------------------------------------
    // Shared 1x DSP48E1 (25x18) sequential MAC for Rescale & Finalize
    // ------------------------------------------------------------------------
    (* use_dsp = "yes" *) reg signed [42:0] mac_p;
    (* dont_touch = "true" *) reg signed [24:0] mac_a;
    (* dont_touch = "true" *) reg signed [17:0] mac_b;
    reg [2:0]         mac_shift_sel; // 0:<<0, 1:<<16, 2:<<32, 3:<<48
    reg [2:0]         mac_shift_d1;
    reg signed [63:0] mac_acc64;
    reg signed [63:0] mac_final_sum_r;
    reg signed [63:0] resc_rnd_r;

    wire signed [63:0] mac_p_ext =
        (mac_shift_d1 == 3'd0) ? {{21{mac_p[42]}}, mac_p} :
        (mac_shift_d1 == 3'd1) ? {{5{mac_p[42]}},  mac_p, 16'd0} :
        (mac_shift_d1 == 3'd2) ? {mac_p[31:0], 32'd0} :
                                 {mac_p[15:0], 48'd0};

    // Lane selection helper for Rescale / Finalize (reads isolated FF capture regs)
    wire [1:0] cur_lane = (state == ST_B1_RESC_MAC) ? resc_lane : fin_lane;
    wire signed [39:0] cur_acc40 =
        (cur_lane == 2'd0) ? cap_a0 :
        (cur_lane == 2'd1) ? cap_a1 :
        (cur_lane == 2'd2) ? cap_a2 :
                             cap_a3;

    // ------------------------------------------------------------------------
    // K-Pass 4-stage balanced 8-lane dot product (sync BRAM read for Q)
    // ------------------------------------------------------------------------
    wire [3:0]  cur_h    = kh_base_h[3:0] + m_r[3:0];
    wire [6:0]  q_rd_idx = cur_q_base + {2'd0, cur_c};
    wire [63:0] k_rd_val = half_r ? kv_beat_r[127:64] : kv_beat_r[63:0];

    reg        k_v_s0;
    reg [3:0]  k_h_s0;
    reg        k_qodd_s0;
    reg [63:0] k_val_s0;

    // Register BRAM mux output before multiplier for 150 MHz+
    reg        k_v_s0b;
    reg [3:0]  k_h_s0b;
    reg [63:0] k_q_s0b;
    reg [63:0] k_val_s0b;

    reg               k_v_s1;
    reg [3:0]         k_h_s1;
    (* use_dsp = "yes" *) reg signed [15:0] k_prod_s1 [0:7];

    reg               k_v_s2;
    reg [3:0]         k_h_s2;
    reg signed [17:0] k_sum4_a_s2;
    reg signed [17:0] k_sum4_b_s2;

    reg               k_v_s3;
    reg [3:0]         k_h_s3;
    reg signed [18:0] k_sum8_s3;

    // ------------------------------------------------------------------------
    // V-Pass 2-stage RMW pipeline (4 x 17x8 signed DSP multiplies)
    // ------------------------------------------------------------------------
    wire [6:0]  q_idx_v     = cur_q_base + {2'd0, cur_c};
    wire [7:0]  proc_addr_v = {q_idx_v, sub_r[0]};
    wire [31:0] cur_v4      = kv_beat_r[32*sub_r +: 32];

    reg               v_s1;
    reg [7:0]         v_waddr_s1;
    (* dont_touch = "true" *) reg signed [16:0] v_prob_s1;
    (* dont_touch = "true" *) reg [31:0]        v_v4_s1;

    reg               v_s2;
    reg [7:0]         v_waddr_s2;
    reg signed [39:0] v_acc0_s2, v_acc1_s2, v_acc2_s2, v_acc3_s2;
    (* use_dsp = "yes" *) reg signed [24:0] v_prod0_s2, v_prod1_s2, v_prod2_s2, v_prod3_s2;

    // ------------------------------------------------------------------------
    // Synchronous BRAM read/write ports
    // ------------------------------------------------------------------------
    reg        exp_wr_en;
    reg [9:0]  exp_wr_addr;
    reg [15:0] exp_wr_data;
    reg        exp_rd_en;
    reg [9:0]  exp_rd_addr;

    always @(posedge clk) begin
        if (exp_wr_en) begin
            exp_lut[exp_wr_addr] <= exp_wr_data;
        end
        if (exp_rd_en) begin
            exp_rd_q <= exp_lut[exp_rd_addr];
        end
    end

    wire        q_wr_en   = (state == ST_LOAD_Q) && q_ld_pending;
    wire [5:0]  q_wr_addr = q_ld_wr_idx[5:0];
    wire        q_rd_en   = (state == ST_K_PROC);
    wire [5:0]  q_rd_addr = q_rd_idx[6:1];

    always @(posedge clk) begin
        if (q_wr_en) begin
            q_even[q_wr_addr] <= sram_rd_data_i[63:0];
            q_odd[q_wr_addr]  <= sram_rd_data_i[127:64];
        end
        if (q_rd_en) begin
            q_even_q <= q_even[q_rd_addr];
            q_odd_q  <= q_odd[q_rd_addr];
        end
    end

    wire        st_wr_en   = (state == ST_K_STORE) && (ks_phase == 2'd0) && (aux_h < num_heads_i);
    wire [9:0]  st_wr_addr = {cur_t[5:0], aux_h[3:0]};
    wire        st_rd_en   = (state == ST_B2_PCOMP) && !p_iss_done;
    wire [9:0]  st_rd_addr = {p_t[5:0], p_h[3:0]};

    always @(posedge clk) begin
        if (st_wr_en) begin
            score_tile[st_wr_addr] <= score_acc[aux_h[3:0]];
        end
        if (st_rd_en) begin
            st_rd_q <= score_tile[st_rd_addr];
        end
    end

    wire        pt_wr_en   = p_exp_v2;
    wire [9:0]  pt_wr_addr = p_exp_th2;
    wire [15:0] pt_wr_data = p_exp_in_range2 ? exp_rd_q2 : 16'd0;
    wire        pt_rd_en   = (state == ST_V_LOAD_P) && (aux_h < num_heads_i);
    wire [9:0]  pt_rd_addr = {cur_t[5:0], aux_h[3:0]};

    always @(posedge clk) begin
        if (pt_wr_en) begin
            p_tile[pt_wr_addr] <= pt_wr_data;
        end
        if (pt_rd_en) begin
            pt_rd_q <= p_tile[pt_rd_addr];
        end
    end

    // Mux acc_b0..b3 read/write ports cleanly across mutually exclusive states
    reg               acc_rd_en;
    reg [7:0]         acc_rd_addr;
    reg               acc_wr_en;
    reg [7:0]         acc_wr_addr;
    reg signed [39:0] acc_wr0, acc_wr1, acc_wr2, acc_wr3;

    always @(*) begin
        acc_rd_en   = 1'b0;
        acc_rd_addr = 8'd0;
        acc_wr_en   = 1'b0;
        acc_wr_addr = 8'd0;
        acc_wr0     = 40'sd0;
        acc_wr1     = 40'sd0;
        acc_wr2     = 40'sd0;
        acc_wr3     = 40'sd0;

        case (state)
            ST_INIT_ZERO: begin
                acc_wr_en   = 1'b1;
                acc_wr_addr = init_rem_r[7:0] - 8'd1;
            end
            ST_B1_RESC_RD: begin
                acc_rd_en   = 1'b1;
                acc_rd_addr = head_acc_base + {2'd0, resc_w};
            end
            ST_B1_RESC_WR: begin
                acc_wr_en   = 1'b1;
                acc_wr_addr = head_acc_base + {2'd0, resc_w};
                acc_wr0     = resc_new0;
                acc_wr1     = resc_new1;
                acc_wr2     = resc_new2;
                acc_wr3     = resc_new3;
            end
            ST_V_PROC: begin
                acc_rd_en   = 1'b1;
                acc_rd_addr = proc_addr_v;
            end
            ST_FIN_RD: begin
                acc_rd_en   = 1'b1;
                acc_rd_addr = head_acc_base + {2'd0, fin_w};
            end
            default: begin
            end
        endcase

        if (v_s2) begin
            acc_wr_en   = 1'b1;
            acc_wr_addr = v_waddr_s2;
            acc_wr0     = v_acc0_s2 + {{15{v_prod0_s2[24]}}, v_prod0_s2};
            acc_wr1     = v_acc1_s2 + {{15{v_prod1_s2[24]}}, v_prod1_s2};
            acc_wr2     = v_acc2_s2 + {{15{v_prod2_s2[24]}}, v_prod2_s2};
            acc_wr3     = v_acc3_s2 + {{15{v_prod3_s2[24]}}, v_prod3_s2};
        end
    end

    always @(posedge clk) begin
        if (acc_wr_en) begin
            acc_b0[acc_wr_addr] <= acc_wr0;
            acc_b1[acc_wr_addr] <= acc_wr1;
            acc_b2[acc_wr_addr] <= acc_wr2;
            acc_b3[acc_wr_addr] <= acc_wr3;
        end
        if (acc_rd_en) begin
            acc_rd0_q <= acc_b0[acc_rd_addr];
            acc_rd1_q <= acc_b1[acc_rd_addr];
            acc_rd2_q <= acc_b2[acc_rd_addr];
            acc_rd3_q <= acc_b3[acc_rd_addr];
        end
    end

    // Combinational exp_lut write/read mux
    always @(*) begin
        exp_wr_en   = 1'b0;
        exp_wr_addr = {exp_beat_cnt, exp_wr_sub};
        exp_wr_data = 16'd0;
        if (exp_wr_active) begin
            exp_wr_en = 1'b1;
            case (exp_wr_sub)
                2'd0: exp_wr_data = exp_beat_r[15:0];
                2'd1: exp_wr_data = exp_beat_r[47:32];
                2'd2: exp_wr_data = exp_beat_r[79:64];
                2'd3: exp_wr_data = exp_beat_r[111:96];
            endcase
        end

        exp_rd_en   = 1'b0;
        exp_rd_addr = 10'd0;
        if (rq_out_valid && !rq_out_meta[10]) begin
            exp_rd_en   = 1'b1;
            exp_rd_addr = rq_out_x[31] ? 10'd0 : rq_out_x[9:0];
        end
    end

    // Saturation helper for Finalize (matches FixedPoint.hpp sat8: [-127, 127])
    function [7:0] sat8_fn;
        input signed [31:0] val;
        begin
            if (val > 32'sd127)
                sat8_fn = 8'h7F;
            else if (val < -32'sd127)
                sat8_fn = 8'h81;
            else
                sat8_fn = val[7:0];
        end
    endfunction

    // Combinational helpers
    wire [12:0] rem_len    = block_len_i - tile_start;
    wire [6:0]  next_tlen  = (rem_len > 13'd64) ? 7'd64 : rem_len[6:0];
    wire signed [31:0] diff_p    = $signed(p_m_r2) - $signed(p_st_data2);
    wire [32:0] div_rem_shift    = {div_rem[31:0], div_num[47]};
    wire [63:0] mac_final_sum    = mac_acc64 + mac_p_ext;
    wire signed [63:0] resc_rnd  = $signed(mac_final_sum_r) + 64'sd16384;
    wire [63:0] norm_rnd         = mac_final_sum_r + 64'h0000_0000_8000_0000;
    wire [7:0]  fin_sat_byte     = sat8_fn(rq_out_x);

    integer i;
    reg signed [7:0] qa, kb, vb;
    reg [16:0] l_lo_sum;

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
            exp_cache_valid    <= 1'b0;
            exp_cache_ddr      <= 32'd0;
            exp_cache_hit_r    <= 1'b0;
            q_ld_cnt           <= 7'd0;
            q_ld_wr_idx        <= 7'd0;
            q_ld_active_r      <= 1'b0;
            q_sram_rd_en_r     <= 1'b0;
            q_ld_pending       <= 1'b0;
            q_sram_addr        <= {ACT_AW{1'b0}};
            exp_beat_cnt       <= 8'd0;
            exp_wr_sub         <= 2'd0;
            exp_beat_r         <= 128'd0;
            exp_wr_active      <= 1'b0;
            init_rem_r         <= 9'd0;
            ks_phase           <= 2'd0;
            ks_sa_r            <= 32'sd0;
            ks_tm_r            <= 32'sd0;
            ks_tm_we_r         <= 16'd0;
            ks_sa_clr_r        <= 16'd0;
            b1_mvalid_r        <= 1'b0;
            b1_tmax_r          <= 32'sd0;
            b1_mreg_r          <= 32'sd0;
            b1_gt_r            <= 1'b0;
            b1_diff_r          <= 32'sd0;
            tile_start          <= 13'd0;
            cur_tlen            <= 7'd0;
            cur_tlen_m1_r       <= 7'd0;
            words_per_head_m1_r <= 6'd0;
            tile_more_r         <= 1'b0;
            tile_k_addr        <= 32'd0;
            tile_v_addr        <= 32'd0;
            tile_kv_bytes      <= 32'd0;
            cur_tile_beats     <= 24'd0;
            cur_t              <= 7'd0;
            cur_kv_beat        <= 7'd0;
            kv_beat_r          <= 128'd0;
            half_r             <= 1'b0;
            sub_r              <= 2'd0;
            m_r                <= 5'd0;
            cur_kh             <= 5'd0;
            cur_c              <= 5'd0;
            kh_base_h          <= 5'd0;
            kh_q_base          <= 7'd0;
            cur_q_base         <= 7'd0;
            row_last_beat      <= 1'b0;
            drain_cnt          <= 3'd0;
            aux_h              <= 5'd0;
            aux_pend           <= 1'b0;
            aux_h_d1           <= 5'd0;
            alpha_r            <= 16'd0;
            head_acc_base      <= 8'd0;
            resc_w             <= 6'd0;
            resc_lane          <= 2'd0;
            cap_a0             <= 40'sd0;
            cap_a1             <= 40'sd0;
            cap_a2             <= 40'sd0;
            cap_a3             <= 40'sd0;
            resc_new0          <= 40'sd0;
            resc_new1          <= 40'sd0;
            resc_new2          <= 40'sd0;
            resc_new3          <= 40'sd0;
            mac_step           <= 4'd0;
            mac_p              <= 43'sd0;
            mac_a              <= 25'sd0;
            mac_b              <= 18'sd0;
            mac_shift_sel      <= 3'd0;
            mac_shift_d1       <= 3'd0;
            mac_acc64          <= 64'sd0;
            mac_final_sum_r    <= 64'sd0;
            resc_rnd_r         <= 64'sd0;
            p_t                <= 7'd0;
            p_h                <= 5'd0;
            p_iss_done         <= 1'b0;
            p_st_v             <= 1'b0;
            p_st_th            <= 10'd0;
            p_st_v2            <= 1'b0;
            p_st_th2           <= 10'd0;
            p_st_data2         <= 32'd0;
            p_m_r2             <= 32'sd0;
            p_exp_v            <= 1'b0;
            p_exp_in_range     <= 1'b0;
            p_exp_th           <= 10'd0;
            p_exp_v2           <= 1'b0;
            p_exp_in_range2    <= 1'b0;
            p_exp_th2          <= 10'd0;
            p_exp_v3           <= 1'b0;
            p_exp_h3           <= 4'd0;
            p_exp_v4           <= 1'b0;
            p_exp_h4           <= 4'd0;
            p_exp_c4           <= 1'b0;
            pt_wr_data_r       <= 16'd0;
            fin_rq_v_r         <= 1'b0;
            fin_sat_byte_r     <= 8'd0;
            exp_rd_q2          <= 16'd0;
            p_done_cnt         <= 11'd0;
            p_total            <= 11'd0;
            fin_l_r            <= 32'd0;
            div_num            <= 48'd0;
            div_den            <= 32'd0;
            div_rem            <= 32'd0;
            div_rem_sh_r       <= 33'd0;
            div_sub_r          <= 33'd0;
            div_q              <= 48'd0;
            div_cnt            <= 6'd0;
            inv_l_r            <= 48'd0;
            fin_w              <= 6'd0;
            fin_lane           <= 2'd0;
            fin_byte_cnt       <= 4'd0;
            fin_beat_r         <= 128'd0;
            fin_wr_addr        <= {ACT_AW{1'b0}};
            fin_out_cnt        <= 11'd0;
            rq_in_valid        <= 1'b0;
            rq_in_x            <= 32'sd0;
            rq_in_m            <= 32'sd0;
            rq_in_s            <= 32'd0;
            rq_in_meta         <= 11'd0;
            k_v_s0             <= 1'b0;
            k_h_s0             <= 4'd0;
            k_qodd_s0          <= 1'b0;
            k_val_s0           <= 64'd0;
            k_v_s0b            <= 1'b0;
            k_h_s0b            <= 4'd0;
            k_q_s0b            <= 64'd0;
            k_val_s0b          <= 64'd0;
            k_v_s1             <= 1'b0;
            k_h_s1             <= 4'd0;
            k_v_s2             <= 1'b0;
            k_h_s2             <= 4'd0;
            k_sum4_a_s2        <= 18'sd0;
            k_sum4_b_s2        <= 18'sd0;
            k_v_s3             <= 1'b0;
            k_h_s3             <= 4'd0;
            k_sum8_s3          <= 19'sd0;
            v_s1               <= 1'b0;
            v_waddr_s1         <= 8'd0;
            v_prob_s1          <= 17'sd0;
            v_v4_s1            <= 32'd0;
            v_s2               <= 1'b0;
            v_waddr_s2         <= 8'd0;
            v_acc0_s2          <= 40'sd0;
            v_acc1_s2          <= 40'sd0;
            v_acc2_s2          <= 40'sd0;
            v_acc3_s2          <= 40'sd0;
            v_prod0_s2         <= 25'sd0;
            v_prod1_s2         <= 25'sd0;
            v_prod2_s2         <= 25'sd0;
            v_prod3_s2         <= 25'sd0;
            for (i = 0; i < 8; i = i + 1) begin
                k_prod_s1[i] <= 16'sd0;
            end
            for (i = 0; i < 16; i = i + 1) begin
                m_valid[i]   <= 1'b0;
                m_reg[i]     <= 32'sd0;
                l_lo[i]      <= 16'd0;
                l_hi[i]      <= 16'd0;
                score_acc[i] <= 32'sd0;
                tile_max[i]  <= 32'sd0;
                p_cur[i]     <= 16'd0;
            end
        end else begin
            // Defaults
            done_o       <= 1'b0;
            sram_wr_en_o <= 1'b0;
            rq_in_valid  <= 1'b0;
            p_st_v       <= 1'b0;
            p_st_v2      <= 1'b0;
            p_exp_v      <= 1'b0;
            p_exp_v2     <= 1'b0;
            p_exp_v3     <= 1'b0;
            p_exp_v4     <= 1'b0;
            fin_rq_v_r   <= 1'b0;
            v_s1         <= 1'b0;
            v_s2         <= 1'b0;
            ks_tm_we_r   <= 16'd0;
            ks_sa_clr_r  <= 16'd0;
            mac_p        <= mac_a * mac_b;
            mac_shift_d1 <= mac_shift_sel;
            for (i = 0; i < 16; i = i + 1) begin
                if (ks_tm_we_r[i]) begin
                    tile_max[i] <= ks_sa_r;
                end
                if (ks_sa_clr_r[i]) begin
                    score_acc[i] <= 32'sd0;
                end
            end

            // ----------------------------------------------------------------
            // K-Pass 5-stage pipeline advance (BRAM output registered in s0b)
            // ----------------------------------------------------------------
            k_v_s0  <= 1'b0;
            k_v_s0b <= k_v_s0;
            k_h_s0b <= k_h_s0;
            if (k_v_s0) begin
                k_q_s0b   <= k_qodd_s0 ? q_odd_q : q_even_q;
                k_val_s0b <= k_val_s0;
            end

            k_v_s1 <= k_v_s0b;
            k_h_s1 <= k_h_s0b;
            if (k_v_s0b) begin
                for (i = 0; i < 8; i = i + 1) begin
                    qa = k_q_s0b[8*i +: 8];
                    kb = k_val_s0b[8*i +: 8];
                    k_prod_s1[i] <= qa * kb;
                end
            end

            k_v_s2 <= k_v_s1;
            k_h_s2 <= k_h_s1;
            if (k_v_s1) begin
                k_sum4_a_s2 <= ($signed({{2{k_prod_s1[0][15]}}, k_prod_s1[0]}) + $signed({{2{k_prod_s1[1][15]}}, k_prod_s1[1]})) +
                               ($signed({{2{k_prod_s1[2][15]}}, k_prod_s1[2]}) + $signed({{2{k_prod_s1[3][15]}}, k_prod_s1[3]}));
                k_sum4_b_s2 <= ($signed({{2{k_prod_s1[4][15]}}, k_prod_s1[4]}) + $signed({{2{k_prod_s1[5][15]}}, k_prod_s1[5]})) +
                               ($signed({{2{k_prod_s1[6][15]}}, k_prod_s1[6]}) + $signed({{2{k_prod_s1[7][15]}}, k_prod_s1[7]}));
            end

            k_v_s3 <= k_v_s2;
            k_h_s3 <= k_h_s2;
            if (k_v_s2) begin
                k_sum8_s3 <= $signed({k_sum4_a_s2[17], k_sum4_a_s2}) + $signed({k_sum4_b_s2[17], k_sum4_b_s2});
            end

            if (k_v_s3) begin
                score_acc[k_h_s3] <= score_acc[k_h_s3] + {{13{k_sum8_s3[18]}}, k_sum8_s3};
            end

            // ----------------------------------------------------------------
            // V-Pass pipeline advance (s1 -> s2)
            // ----------------------------------------------------------------
            if (v_s1) begin
                v_s2       <= 1'b1;
                v_waddr_s2 <= v_waddr_s1;
                v_acc0_s2  <= acc_rd0_q;
                v_acc1_s2  <= acc_rd1_q;
                v_acc2_s2  <= acc_rd2_q;
                v_acc3_s2  <= acc_rd3_q;
                vb = v_v4_s1[7:0];   v_prod0_s2 <= v_prob_s1 * vb;
                vb = v_v4_s1[15:8];  v_prod1_s2 <= v_prob_s1 * vb;
                vb = v_v4_s1[23:16]; v_prod2_s2 <= v_prob_s1 * vb;
                vb = v_v4_s1[31:24]; v_prod3_s2 <= v_prob_s1 * vb;
            end

            // ----------------------------------------------------------------
            // P-compute output collector (always active in ST_B2_PCOMP)
            // Extra register stage isolates exp_lut BRAM output from l_reg adder
            // ----------------------------------------------------------------
            if (rq_out_valid && !rq_out_meta[10] && state == ST_B2_PCOMP) begin
                p_exp_v        <= 1'b1;
                p_exp_in_range <= rq_out_x[31] || (rq_out_x < 32'sd1024);
                p_exp_th       <= rq_out_meta[9:0];
            end
            if (p_exp_v) begin
                p_exp_v2        <= 1'b1;
                p_exp_in_range2 <= p_exp_in_range;
                p_exp_th2       <= p_exp_th;
                exp_rd_q2       <= exp_rd_q;
            end
            if (p_exp_v2) begin
                p_exp_v3     <= 1'b1;
                p_exp_h3     <= p_exp_th2[3:0];
                pt_wr_data_r <= pt_wr_data;
            end
            if (p_exp_v3) begin
                l_lo_sum        = {1'b0, l_lo[p_exp_h3]} + {1'b0, pt_wr_data_r};
                l_lo[p_exp_h3] <= l_lo_sum[15:0];
                p_exp_v4       <= 1'b1;
                p_exp_h4       <= p_exp_h3;
                p_exp_c4       <= l_lo_sum[16];
            end
            if (p_exp_v4) begin
                l_hi[p_exp_h4] <= l_hi[p_exp_h4] + {15'd0, p_exp_c4};
                p_done_cnt     <= p_done_cnt + 11'd1;
            end

            // ----------------------------------------------------------------
            // Finalize output collector (registered sat8 cuts u_rq -> fin_beat_r)
            // ----------------------------------------------------------------
            fin_rq_v_r <= rq_out_valid && rq_out_meta[10];
            if (rq_out_valid && rq_out_meta[10]) begin
                fin_sat_byte_r <= fin_sat_byte;
            end
            if (fin_rq_v_r) begin
                fin_beat_r[{fin_byte_cnt, 3'd0} +: 8] <= fin_sat_byte_r;
                fin_out_cnt <= fin_out_cnt + 11'd1;
                if (fin_byte_cnt == 4'd15) begin
                    fin_byte_cnt   <= 4'd0;
                    sram_wr_en_o   <= 1'b1;
                    sram_wr_addr_o <= fin_wr_addr;
                    sram_wr_data_o <= {fin_sat_byte_r, fin_beat_r[119:0]};
                    fin_wr_addr    <= fin_wr_addr + {{(ACT_AW-1){1'b0}}, 1'b1};
                end else begin
                    fin_byte_cnt <= fin_byte_cnt + 4'd1;
                end
            end

            // ----------------------------------------------------------------
            // Main FSM
            // ----------------------------------------------------------------
            case (state)
                ST_IDLE: begin
                    rd_cmd_valid_o <= 1'b0;
                    exp_wr_active  <= 1'b0;
                    if (start_i) begin
                        err_o         <= 1'b0;
                        q_ld_cnt        <= 7'd0;
                        q_ld_wr_idx     <= 7'd0;
                        q_ld_active_r   <= (dim_beats_i != 7'd0);
                        q_sram_rd_en_r  <= (dim_beats_i != 7'd0);
                        q_ld_pending    <= 1'b0;
                        exp_cache_hit_r <= exp_cache_valid && (exp_cache_ddr == exp_lut_ddr_i);
                        q_sram_addr   <= q_act_i[ACT_AW+3:4];
                        tile_start    <= 13'd0;
                        tile_k_addr   <= keys_ddr_i;
                        tile_v_addr   <= values_ddr_i;
                        tile_kv_bytes <= {15'd0, kv_row_beats_i, 10'd0}; // 64 * (kv_row_beats * 16)
                        fin_wr_addr   <= out_act_i[ACT_AW+3:4];
                        fin_byte_cnt  <= 4'd0;
                        fin_out_cnt   <= 11'd0;
                        for (i = 0; i < 16; i = i + 1) begin
                            score_acc[i] <= 32'sd0;
                        end
                        state <= ST_LOAD_Q;
                    end
                end

                ST_LOAD_Q: begin
                    if (q_ld_pending) begin
                        q_ld_wr_idx <= q_ld_wr_idx + 7'd1;
                    end
                    if (q_ld_active_r) begin
                        q_ld_pending   <= 1'b1;
                        q_ld_cnt       <= q_ld_cnt + 7'd1;
                        q_ld_active_r  <= (q_ld_cnt + 7'd1 < dim_beats_i);
                        q_sram_rd_en_r <= (q_ld_cnt + 7'd1 < dim_beats_i);
                        q_sram_addr    <= q_sram_addr + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        q_ld_pending   <= 1'b0;
                        q_sram_rd_en_r <= 1'b0;
                        if (!q_ld_pending) begin
                            if (exp_cache_hit_r) begin
                                init_rem_r <= dim_words_i;
                                state      <= first_block_i ? ST_INIT_ZERO : ST_TILE_SETUP;
                            end else begin
                                exp_cache_valid <= 1'b0;
                                exp_beat_cnt    <= 8'd0;
                                exp_wr_sub      <= 2'd0;
                                exp_wr_active   <= 1'b0;
                                state           <= ST_EXP_ISSUE;
                            end
                        end
                    end
                end

                ST_EXP_ISSUE: begin
                    if (!rd_cmd_valid_o) begin
                        if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= exp_lut_ddr_i;
                            rd_cmd_row_beats_o <= 24'd256; // 1024 x int32 = 4096 B
                        end
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        state          <= ST_EXP_WAIT;
                    end
                end

                ST_EXP_WAIT: begin
                    if (exp_wr_active) begin
                        if (exp_wr_sub == 2'd3) begin
                            exp_wr_active <= 1'b0;
                            exp_wr_sub    <= 2'd0;
                            if (exp_beat_cnt == 8'd255) begin
                                state <= ST_EXP_DRAIN;
                            end else begin
                                exp_beat_cnt <= exp_beat_cnt + 8'd1;
                            end
                        end else begin
                            exp_wr_sub <= exp_wr_sub + 2'd1;
                        end
                    end else if (rd_out_valid_i) begin
                        exp_beat_r    <= rd_out_data_i;
                        exp_wr_sub    <= 2'd0;
                        exp_wr_active <= 1'b1;
                    end
                end

                ST_EXP_DRAIN: begin
                    if (!rd_busy_i) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else begin
                            exp_cache_valid <= 1'b1;
                            exp_cache_ddr   <= exp_lut_ddr_i;
                            init_rem_r      <= dim_words_i;
                            state           <= first_block_i ? ST_INIT_ZERO : ST_TILE_SETUP;
                        end
                    end
                end

                ST_INIT_ZERO: begin
                    if (init_rem_r <= 9'd1) begin
                        for (i = 0; i < 16; i = i + 1) begin
                            m_valid[i] <= 1'b0;
                            m_reg[i]   <= 32'sd0;
                            l_lo[i]    <= 16'd0;
                            l_hi[i]    <= 16'd0;
                        end
                        state <= ST_TILE_SETUP;
                    end else begin
                        init_rem_r <= init_rem_r - 9'd1;
                    end
                end

                ST_TILE_SETUP: begin
                    cur_tlen <= next_tlen;
                    state    <= ST_TILE_SETUP2;
                end

                ST_TILE_SETUP2: begin
                    tile_more_r         <= (tile_start + {6'd0, cur_tlen} < block_len_i);
                    cur_tlen_m1_r       <= cur_tlen - 7'd1;
                    words_per_head_m1_r <= words_per_head - 6'd1;
                    cur_tile_beats      <= cur_tlen * kv_row_beats_i;
                    p_total        <= cur_tlen * num_heads_i;
                    cur_t          <= 7'd0;
                    cur_kv_beat    <= 7'd0;
                    cur_kh         <= 5'd0;
                    cur_c          <= 5'd0;
                    kh_base_h      <= 5'd0;
                    kh_q_base      <= 7'd0;
                    cur_q_base     <= 7'd0;
                    state          <= ST_K_ISSUE;
                end

                // -------------------- STEP A: K-Pass --------------------
                ST_K_ISSUE: begin
                    if (!rd_cmd_valid_o) begin
                        if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= tile_k_addr;
                            rd_cmd_row_beats_o <= cur_tile_beats;
                        end
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        state          <= ST_K_WAIT;
                    end
                end

                ST_K_WAIT: begin
                    if (rd_out_valid_i) begin
                        kv_beat_r     <= rd_out_data_i;
                        half_r        <= 1'b0;
                        m_r           <= 5'd0;
                        cur_q_base    <= kh_q_base;
                        row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                        state         <= ST_K_PROC;
                    end
                end

                ST_K_PROC: begin
                    k_v_s0    <= 1'b1;
                    k_h_s0    <= cur_h;
                    k_qodd_s0 <= q_rd_idx[0];
                    k_val_s0  <= k_rd_val;

                    if (m_r + 5'd1 < kv_mul_i) begin
                        m_r        <= m_r + 5'd1;
                        cur_q_base <= cur_q_base + {2'd0, chunks_per_head_i};
                    end else begin
                        m_r <= 5'd0;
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
                                cur_kv_beat <= 7'd0;
                                drain_cnt   <= 3'd5; // sync BRAM + s0b reg + 4-stage dot pipeline
                                state       <= ST_K_DRAIN;
                            end else begin
                                cur_kv_beat <= cur_kv_beat + 7'd1;
                                state       <= ST_K_WAIT;
                            end
                        end
                    end
                end

                ST_K_DRAIN: begin
                    if (drain_cnt == 3'd0) begin
                        aux_h    <= 5'd0;
                        ks_phase <= 2'd0;
                        state    <= ST_K_STORE;
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                ST_K_STORE: begin
                    if (aux_h < num_heads_i) begin
                        if (ks_phase == 2'd0) begin
                            ks_sa_r  <= score_acc[aux_h[3:0]];
                            ks_tm_r  <= tile_max[aux_h[3:0]];
                            ks_phase <= 2'd1;
                        end else if (ks_phase == 2'd1) begin
                            ks_tm_we_r[aux_h[3:0]]  <= (cur_t == 7'd0) || ($signed(ks_sa_r) > $signed(ks_tm_r));
                            ks_sa_clr_r[aux_h[3:0]] <= 1'b1;
                            ks_phase <= 2'd2;
                        end else begin
                            aux_h    <= aux_h + 5'd1;
                            ks_phase <= 2'd0;
                        end
                    end else begin
                        ks_phase <= 2'd0;
                        if (cur_t >= cur_tlen_m1_r) begin
                            state <= ST_K_DMA_WAIT;
                        end else begin
                            cur_t <= cur_t + 7'd1;
                            state <= ST_K_WAIT;
                        end
                    end
                end

                ST_K_DMA_WAIT: begin
                    if (!rd_busy_i) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else begin
                            aux_h         <= 5'd0;
                            head_acc_base <= 8'd0;
                            state         <= ST_B1_HEAD;
                        end
                    end
                end

                // -------------------- STEP B1: Online Max & Rescale --------------------
                ST_B1_HEAD: begin
                    if (aux_h >= num_heads_i) begin
                        p_t        <= 7'd0;
                        p_h        <= 5'd0;
                        p_iss_done <= 1'b0;
                        p_done_cnt <= 11'd0;
                        state      <= ST_B2_PCOMP;
                    end else begin
                        b1_mvalid_r <= m_valid[aux_h[3:0]];
                        b1_tmax_r   <= tile_max[aux_h[3:0]];
                        b1_mreg_r   <= m_reg[aux_h[3:0]];
                        state       <= ST_B1_HEAD2;
                    end
                end

                ST_B1_HEAD2: begin
                    b1_gt_r   <= ($signed(b1_tmax_r) > $signed(b1_mreg_r));
                    b1_diff_r <= $signed(b1_tmax_r) - $signed(b1_mreg_r);
                    state     <= ST_B1_HEAD3;
                end

                ST_B1_HEAD3: begin
                    if (!b1_mvalid_r) begin
                        m_reg[aux_h[3:0]]   <= b1_tmax_r;
                        m_valid[aux_h[3:0]] <= 1'b1;
                        aux_h               <= aux_h + 5'd1;
                        head_acc_base       <= head_acc_base + {2'd0, words_per_head};
                        state               <= ST_B1_HEAD;
                    end else if (b1_gt_r) begin
                        rq_in_valid       <= 1'b1;
                        rq_in_x           <= b1_diff_r;
                        rq_in_m           <= score_rq_m_i;
                        rq_in_s           <= {26'd0, score_rq_s_i};
                        rq_in_meta        <= 11'd0;
                        m_reg[aux_h[3:0]] <= b1_tmax_r;
                        state             <= ST_B1_ALPHA_RQ;
                    end else begin
                        aux_h         <= aux_h + 5'd1;
                        head_acc_base <= head_acc_base + {2'd0, words_per_head};
                        state         <= ST_B1_HEAD;
                    end
                end

                ST_B1_ALPHA_RQ: begin
                    if (rq_out_valid) begin
                        p_exp_in_range <= rq_out_x[31] || (rq_out_x < 32'sd1024);
                        state          <= ST_B1_ALPHA_RD;
                    end
                end

                ST_B1_ALPHA_RD: begin
                    alpha_r   <= p_exp_in_range ? exp_rd_q : 16'd0;
                    mac_step  <= 3'd0;
                    mac_acc64 <= 64'sd0;
                    state     <= ST_B1_RESCALE_L;
                end

                ST_B1_RESCALE_L: begin
                    // 2 partial products for unsigned 32-bit l_reg[aux_h] * unsigned 16-bit alpha_r
                    case (mac_step)
                        4'd0: begin
                            mac_a         <= {9'd0, l_lo[aux_h[3:0]]};
                            mac_b         <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a         <= {9'd0, l_hi[aux_h[3:0]]};
                            mac_b         <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_acc64 <= mac_final_sum; // adds p0
                            mac_step  <= 4'd3;
                        end
                        4'd3: begin
                            mac_final_sum_r <= mac_final_sum; // p0 + (p1 << 16)
                            mac_step        <= 4'd4;
                        end
                        4'd4: begin
                            resc_rnd_r <= resc_rnd;
                            mac_step   <= 4'd5;
                        end
                        4'd5: begin
                            l_lo[aux_h[3:0]] <= resc_rnd_r[30:15];
                            l_hi[aux_h[3:0]] <= resc_rnd_r[46:31];
                            resc_w           <= 6'd0;
                            state            <= ST_B1_RESC_RD;
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_B1_RESC_RD: begin
                    resc_lane <= 2'd0;
                    mac_step  <= 4'd0;
                    mac_acc64 <= 64'sd0;
                    state     <= ST_B1_RESC_CAP;
                end

                ST_B1_RESC_CAP: begin
                    cap_a0 <= acc_rd0_q;
                    cap_a1 <= acc_rd1_q;
                    cap_a2 <= acc_rd2_q;
                    cap_a3 <= acc_rd3_q;
                    state  <= ST_B1_RESC_MAC;
                end

                ST_B1_RESC_MAC: begin
                    case (mac_step)
                        4'd0: begin
                            mac_a         <= {9'd0, cur_acc40[15:0]};
                            mac_b         <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd0;
                            mac_acc64     <= 64'sd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a         <= {cur_acc40[39], cur_acc40[39:16]};
                            mac_b         <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_acc64 <= mac_final_sum; // p0
                            mac_step  <= 4'd3;
                        end
                        4'd3: begin
                            mac_final_sum_r <= mac_final_sum;
                            mac_step        <= 4'd4;
                        end
                        4'd4: begin
                            case (resc_lane)
                                2'd0: resc_new0 <= resc_rnd[54:15];
                                2'd1: resc_new1 <= resc_rnd[54:15];
                                2'd2: resc_new2 <= resc_rnd[54:15];
                                2'd3: resc_new3 <= resc_rnd[54:15];
                            endcase
                            mac_step <= 4'd0;
                            if (resc_lane == 2'd3) begin
                                state <= ST_B1_RESC_WR;
                            end else begin
                                resc_lane <= resc_lane + 2'd1;
                            end
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_B1_RESC_WR: begin
                    if (resc_w >= words_per_head_m1_r) begin
                        aux_h         <= aux_h + 5'd1;
                        head_acc_base <= head_acc_base + {2'd0, words_per_head};
                        state         <= ST_B1_HEAD;
                    end else begin
                        resc_w <= resc_w + 6'd1;
                        state  <= ST_B1_RESC_RD;
                    end
                end

                // -------------------- STEP B2: P-Compute --------------------
                ST_B2_PCOMP: begin
                    if (!p_iss_done) begin
                        p_st_v  <= 1'b1;
                        p_st_th <= {p_t[5:0], p_h[3:0]};
                        if (p_h + 5'd1 >= num_heads_i) begin
                            p_h <= 5'd0;
                            if (p_t >= cur_tlen_m1_r) begin
                                p_iss_done <= 1'b1;
                            end else begin
                                p_t <= p_t + 7'd1;
                            end
                        end else begin
                            p_h <= p_h + 5'd1;
                        end
                    end

                    if (p_st_v) begin
                        p_st_v2    <= 1'b1;
                        p_st_th2   <= p_st_th;
                        p_st_data2 <= st_rd_q;
                        p_m_r2     <= m_reg[p_st_th[3:0]];
                    end

                    if (p_st_v2) begin
                        rq_in_valid <= 1'b1;
                        rq_in_x     <= diff_p;
                        rq_in_m     <= score_rq_m_i;
                        rq_in_s     <= {26'd0, score_rq_s_i};
                        rq_in_meta  <= {1'b0, p_st_th2};
                    end

                    if (p_done_cnt >= p_total) begin
                        cur_t       <= 7'd0;
                        cur_kv_beat <= 7'd0;
                        cur_kh      <= 5'd0;
                        cur_c       <= 5'd0;
                        kh_base_h   <= 5'd0;
                        kh_q_base   <= 7'd0;
                        cur_q_base  <= 7'd0;
                        state       <= ST_V_ISSUE;
                    end
                end

                // -------------------- STEP C: V-Pass --------------------
                ST_V_ISSUE: begin
                    if (!rd_cmd_valid_o) begin
                        if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= tile_v_addr;
                            rd_cmd_row_beats_o <= cur_tile_beats;
                        end
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        aux_h          <= 5'd0;
                        aux_pend       <= 1'b0;
                        aux_h_d1       <= 5'd0;
                        state          <= ST_V_LOAD_P;
                    end
                end

                ST_V_LOAD_P: begin
                    if (aux_pend) begin
                        p_cur[aux_h_d1[3:0]] <= pt_rd_q;
                    end
                    if (aux_h < num_heads_i) begin
                        aux_pend <= 1'b1;
                        aux_h_d1 <= aux_h;
                        aux_h    <= aux_h + 5'd1;
                    end else begin
                        aux_pend <= 1'b0;
                        if (!aux_pend) begin
                            state <= ST_V_WAIT;
                        end
                    end
                end

                ST_V_WAIT: begin
                    if (rd_out_valid_i) begin
                        kv_beat_r     <= rd_out_data_i;
                        sub_r         <= 2'd0;
                        m_r           <= 5'd0;
                        cur_q_base    <= kh_q_base;
                        row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                        state         <= ST_V_PROC;
                    end
                end

                ST_V_PROC: begin
                    v_s1       <= 1'b1;
                    v_waddr_s1 <= proc_addr_v;
                    v_prob_s1  <= $signed({1'b0, p_cur[cur_h]});
                    v_v4_s1    <= cur_v4;

                    if (m_r + 5'd1 < kv_mul_i) begin
                        m_r        <= m_r + 5'd1;
                        cur_q_base <= cur_q_base + {2'd0, chunks_per_head_i};
                    end else begin
                        m_r        <= 5'd0;
                        cur_q_base <= kh_q_base;

                        if (sub_r == 2'd1 || sub_r == 2'd3) begin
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
                                cur_kv_beat <= 7'd0;
                                drain_cnt   <= 3'd2;
                                state       <= ST_V_DRAIN;
                            end else begin
                                cur_kv_beat <= cur_kv_beat + 7'd1;
                                state       <= ST_V_WAIT;
                            end
                        end else begin
                            sub_r <= sub_r + 2'd1;
                        end
                    end
                end

                ST_V_DRAIN: begin
                    if (drain_cnt == 3'd0) begin
                        if (cur_t >= cur_tlen_m1_r) begin
                            state <= ST_V_DMA_WAIT;
                        end else begin
                            cur_t    <= cur_t + 7'd1;
                            aux_h    <= 5'd0;
                            aux_pend <= 1'b0;
                            aux_h_d1 <= 5'd0;
                            state    <= ST_V_LOAD_P;
                        end
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                ST_V_DMA_WAIT: begin
                    if (!rd_busy_i) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else if (tile_more_r) begin
                            tile_start  <= tile_start + 13'd64;
                            tile_k_addr <= tile_k_addr + tile_kv_bytes;
                            tile_v_addr <= tile_v_addr + tile_kv_bytes;
                            state       <= ST_TILE_SETUP;
                        end else if (last_block_i) begin
                            aux_h         <= 5'd0;
                            head_acc_base <= 8'd0;
                            fin_wr_addr   <= out_act_i[ACT_AW+3:4];
                            fin_byte_cnt  <= 4'd0;
                            fin_out_cnt   <= 11'd0;
                            state         <= ST_FIN_HEAD;
                        end else begin
                            err_o  <= 1'b0;
                            done_o <= 1'b1;
                            state  <= ST_IDLE;
                        end
                    end
                end

                // -------------------- STEP D: Finalize --------------------
                ST_FIN_HEAD: begin
                    if (aux_h >= num_heads_i) begin
                        state <= ST_FIN_DRAIN;
                    end else begin
                        fin_l_r <= {l_hi[aux_h[3:0]], l_lo[aux_h[3:0]]};
                        state   <= ST_FIN_HEAD2;
                    end
                end

                ST_FIN_HEAD2: begin
                    if (fin_l_r == 32'd0) begin
                        inv_l_r <= 48'd0;
                        fin_w   <= 6'd0;
                        state   <= ST_FIN_RD;
                    end else begin
                        div_num <= 48'h8000_0000_0000;
                        div_den <= fin_l_r;
                        div_rem <= 32'd0;
                        div_q   <= 48'd0;
                        div_cnt <= 6'd48;
                        state   <= ST_FIN_DIV;
                    end
                end

                ST_FIN_DIV: begin
                    // Stage 1: register shifted remainder and trial subtract
                    div_rem_sh_r <= div_rem_shift;
                    div_sub_r    <= div_rem_shift - {1'b0, div_den};
                    state        <= ST_FIN_DIV2;
                end

                ST_FIN_DIV2: begin
                    // Stage 2: commit rem / q / num
                    if (!div_sub_r[32]) begin
                        div_rem <= div_sub_r[31:0];
                        div_q   <= {div_q[46:0], 1'b1};
                    end else begin
                        div_rem <= div_rem_sh_r[31:0];
                        div_q   <= {div_q[46:0], 1'b0};
                    end
                    div_num <= {div_num[46:0], 1'b0};

                    if (div_cnt == 6'd1) begin
                        inv_l_r <= (!div_sub_r[32]) ? {div_q[46:0], 1'b1} : {div_q[46:0], 1'b0};
                        fin_w   <= 6'd0;
                        state   <= ST_FIN_RD;
                    end else begin
                        div_cnt <= div_cnt - 6'd1;
                        state   <= ST_FIN_DIV;
                    end
                end

                ST_FIN_RD: begin
                    fin_lane  <= 2'd0;
                    mac_step  <= 4'd0;
                    mac_acc64 <= 64'sd0;
                    state     <= ST_FIN_CAP;
                end

                ST_FIN_CAP: begin
                    cap_a0 <= acc_rd0_q;
                    cap_a1 <= acc_rd1_q;
                    cap_a2 <= acc_rd2_q;
                    cap_a3 <= acc_rd3_q;
                    state  <= ST_FIN_MAC;
                end

                ST_FIN_MAC: begin
                    // 6 partial products for exact low-64b of (signed40 cur_acc40) * (unsigned48 inv_l_r):
                    //   step 0: issue acc_lo * inv0 (<<0)
                    //   step 1: issue acc_lo * inv1 (<<16)
                    //   step 2: issue acc_hi * inv0 (<<16), acc p0
                    //   step 3: issue acc_lo * inv2 (<<32), acc p1
                    //   step 4: issue acc_hi * inv1 (<<32), acc p2
                    //   step 5: issue acc_hi * inv2 (<<48), acc p3
                    //   step 6: acc p4
                    //   step 7: register mac_final_sum_r = acc p5
                    //   step 8: emit rounded norm32 to requant_pipe!
                    case (mac_step)
                        4'd0: begin
                            mac_a         <= {9'd0, cur_acc40[15:0]};
                            mac_b         <= {2'b00, inv_l_r[15:0]};
                            mac_shift_sel <= 3'd0;
                            mac_acc64     <= 64'sd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a         <= {9'd0, cur_acc40[15:0]};
                            mac_b         <= {2'b00, inv_l_r[31:16]};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_a         <= {cur_acc40[39], cur_acc40[39:16]};
                            mac_b         <= {2'b00, inv_l_r[15:0]};
                            mac_shift_sel <= 3'd1;
                            mac_acc64     <= mac_final_sum;
                            mac_step      <= 4'd3;
                        end
                        4'd3: begin
                            mac_a         <= {9'd0, cur_acc40[15:0]};
                            mac_b         <= {2'b00, inv_l_r[47:32]};
                            mac_shift_sel <= 3'd2;
                            mac_acc64     <= mac_final_sum;
                            mac_step      <= 4'd4;
                        end
                        4'd4: begin
                            mac_a         <= {cur_acc40[39], cur_acc40[39:16]};
                            mac_b         <= {2'b00, inv_l_r[31:16]};
                            mac_shift_sel <= 3'd2;
                            mac_acc64     <= mac_final_sum;
                            mac_step      <= 4'd5;
                        end
                        4'd5: begin
                            mac_a         <= {cur_acc40[39], cur_acc40[39:16]};
                            mac_b         <= {2'b00, inv_l_r[47:32]};
                            mac_shift_sel <= 3'd3;
                            mac_acc64     <= mac_final_sum;
                            mac_step      <= 4'd6;
                        end
                        4'd6: begin
                            mac_acc64 <= mac_final_sum;
                            mac_step  <= 4'd7;
                        end
                        4'd7: begin
                            mac_final_sum_r <= mac_final_sum;
                            mac_step        <= 4'd8;
                        end
                        4'd8: begin
                            rq_in_valid <= 1'b1;
                            rq_in_x     <= $signed(norm_rnd[63:32]);
                            rq_in_m     <= attend_rq_m_i;
                            rq_in_s     <= {26'd0, attend_rq_s_i};
                            rq_in_meta  <= 11'h400; // meta[10] = 1 -> Finalize
                            mac_step    <= 4'd0;
                            if (fin_lane == 2'd3) begin
                                if (fin_w >= words_per_head_m1_r) begin
                                    aux_h         <= aux_h + 5'd1;
                                    head_acc_base <= head_acc_base + {2'd0, words_per_head};
                                    state         <= ST_FIN_HEAD;
                                end else begin
                                    fin_w <= fin_w + 6'd1;
                                    state <= ST_FIN_RD;
                                end
                            end else begin
                                fin_lane <= fin_lane + 2'd1;
                            end
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_FIN_DRAIN: begin
                    if (fin_out_cnt >= dim_elems) begin
                        err_o  <= 1'b0;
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
