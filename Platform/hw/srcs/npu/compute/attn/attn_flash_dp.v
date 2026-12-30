`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Fused Online-Softmax FlashAttention datapath:
//   - op=2: ATTN_FLASH    (NQ=1, TILE_LEN=64, direct DMA stream, zero MQ overhead)
//   - op=3: ATTN_FLASH_MQ (NQ=1..8, TILE_LEN_MQ=16, shared kv_tile_buf 1x DDR read,
//                          causal / 28-bit speculative tree mask, hardware paged KV
//                          block-table gather with page_len = 16/32/64)
//
// Features (NPU v8, H5a + H5c):
//   - H5a: 4-lane parallel DSP48E1 rescale & finalize matching acc_b0..b3 banks
//   - Block RAM buffers:
//       * exp_lut    : 1024 x 16b     (1 RAMB18, cached by exp_lut_ddr)
//       * q_even/odd : 2 x 512 x 64b  (2 RAMB36, up to 8 queries x 1024 dims)
//       * score_tile : 1024 x 32b     (1 RAMB36)
//       * p_tile     : 2048 x 16b     (1 RAMB36, {q[2:0],t[3:0],h[3:0]} or {0,t[5:0],h[3:0]})
//       * acc_b0..b3 : 4 x 2048 x 40b (10 RAMB36 equiv, 8 queries x 1024 elems)
//       * kv_b0..b3  : 4 x 1024 x 32b (4 RAMB36, shared K/V tile buffer for MQ mode)
//   - Distributed RAM buffers:
//       * m_reg, l_lo, l_hi : 128 entries (8 x 16 persistent online-softmax state)
//       * k_ptab, v_ptab    : 64 x 32b    (hardware page tables for paged_mode=1)
//   - Shared 1x requant_pipe (META_W=13: [12]=finalize, [11]=masked, [10:0]=pt_addr)
//   - 2-cycle/bit exact restoring unsigned divider for inv_l = (1 << 47) / l_reg[q,h]
//   - Read-only DMA (never writes DDR)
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
    input  wire [16:0]        q_act_i,
    input  wire [16:0]        out_act_i,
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

    // H5c MQ / Tree / Paged KV config
    input  wire               is_mq_i,
    input  wire [2:0]         nq_m1_i,
    input  wire               causal_tail_i,
    input  wire               paged_mode_i,
    input  wire [1:0]         page_len_code_i,
    input  wire               use_tree_mask_i,
    input  wire [27:0]        tree_mask_i,
    input  wire [16:0]        k_ptab_act_i,
    input  wire [16:0]        v_ptab_act_i,

    output reg                done_o,
    output reg                err_o,
    output reg                bad_o,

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
    localparam [5:0] ST_PTAB_LOAD    = 6'd39;
    localparam [5:0] ST_EXP_ISSUE    = 6'd2;
    localparam [5:0] ST_EXP_WAIT     = 6'd3;
    localparam [5:0] ST_EXP_DRAIN    = 6'd4;
    localparam [5:0] ST_INIT_ZERO    = 6'd5;
    localparam [5:0] ST_MACRO_SETUP    = 6'd44;
    localparam [5:0] ST_TILE_SETUP     = 6'd6;
    localparam [5:0] ST_TILE_SETUP_CAP = 6'd45;
    localparam [5:0] ST_TILE_SETUP2    = 6'd32;
    localparam [5:0] ST_KV_ISSUE     = 6'd40;
    localparam [5:0] ST_KV_LOAD      = 6'd41;
    localparam [5:0] ST_KV_DMA_WAIT  = 6'd42;
    localparam [5:0] ST_MQ_Q_SETUP   = 6'd43;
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
    reg       rd_busy_r;

    assign sram_wr_strb_o      = 16'hFFFF;
    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = ((state == ST_EXP_WAIT) && !exp_wr_active) ||
                                 (state == ST_KV_LOAD) ||
                                 ((state == ST_K_WAIT) && !is_mq_i) ||
                                 ((state == ST_V_WAIT) && !is_mq_i);

    // ------------------------------------------------------------------------
    // Block RAM buffers
    // ------------------------------------------------------------------------
    (* ram_style = "block" *) reg [15:0] exp_lut    [0:1023];
    (* ram_style = "block" *) reg [63:0] q_even     [0:511];
    (* ram_style = "block" *) reg [63:0] q_odd      [0:511];
    (* ram_style = "block" *) reg [31:0] score_tile [0:1023];
    (* ram_style = "block" *) reg [15:0] p_tile     [0:2047];

    // 4-bank signed 40-bit accumulator memory (2048 x 4 x 40b = 8 queries x 1024 elems)
    (* ram_style = "block" *) reg signed [39:0] acc_b0 [0:2047];
    (* ram_style = "block" *) reg signed [39:0] acc_b1 [0:2047];
    (* ram_style = "block" *) reg signed [39:0] acc_b2 [0:2047];
    (* ram_style = "block" *) reg signed [39:0] acc_b3 [0:2047];

    // Single shared K/V tile buffer for MQ mode (4 x 1024 x 32b = 4 RAMB36 = 16 KiB)
    (* ram_style = "block" *) reg [31:0] kv_b0 [0:1023];
    (* ram_style = "block" *) reg [31:0] kv_b1 [0:1023];
    (* ram_style = "block" *) reg [31:0] kv_b2 [0:1023];
    (* ram_style = "block" *) reg [31:0] kv_b3 [0:1023];

    reg [15:0] exp_rd_q, exp_rd_q2;
    reg [63:0] q_even_q, q_odd_q;
    reg [31:0] st_rd_q;
    reg [15:0] pt_rd_q;
    reg signed [39:0] acc_rd0_q, acc_rd1_q, acc_rd2_q, acc_rd3_q;
    reg [31:0] kv_b0_q, kv_b1_q, kv_b2_q, kv_b3_q;

    // ------------------------------------------------------------------------
    // Distributed RAM buffers (persistent online-softmax & paged KV tables)
    // ------------------------------------------------------------------------
    reg [127:0] m_valid;
    (* ram_style = "distributed" *) reg signed [31:0] m_reg  [0:127];
    (* ram_style = "distributed" *) reg signed [31:0] tm_arr [0:127];
    (* ram_style = "distributed" *) reg        [15:0] l_lo   [0:127];
    (* ram_style = "distributed" *) reg        [15:0] l_hi   [0:127];

    (* ram_style = "distributed" *) reg [31:0] k_ptab [0:63];
    (* ram_style = "distributed" *) reg [31:0] v_ptab [0:63];

    // Cache tag for exp_lut
    reg        exp_cache_valid;
    reg [31:0] exp_cache_ddr;
    reg        exp_cache_hit_r;

    // Per-tile / per-position small registers
    // score_acc split into 16b lo/hi distributed RAM (eliminates 16:1 MUXF7 + 32b carry chain)
    (* ram_style = "distributed" *) reg [15:0]        score_acc_lo [0:15];
    (* ram_style = "distributed" *) reg signed [15:0] score_acc_hi [0:15];
    reg signed [31:0] tile_max  [0:15];
    reg        [15:0] p_cur     [0:15];

    // Geometry helpers
    wire [5:0]  words_per_head = {chunks_per_head_i, 1'b0}; // head_size / 4 (2..32)
    wire [10:0] dim_elems      = {dim_words_i, 2'b00};      // num_heads * head_size (16..1024)
    wire [3:0]  nq_val         = is_mq_i ? ({1'b0, nq_m1_i} + 4'd1) : 4'd1;
    wire [2:0]  nq_m1_eff      = is_mq_i ? nq_m1_i : 3'd0;
    reg  [12:0] causal_start_r;
    reg         cur_t_last_r;

    wire [2:0]  page_shift = (page_len_code_i == 2'd0) ? 3'd4 :
                             (page_len_code_i == 2'd1) ? 3'd5 : 3'd6;
    wire [5:0]  page_mask  = (page_len_code_i == 2'd0) ? 6'd15 :
                             (page_len_code_i == 2'd1) ? 6'd31 : 6'd63;
    wire [6:0]  page_len   = (page_len_code_i == 2'd0) ? 7'd16 :
                             (page_len_code_i == 2'd1) ? 7'd32 : 7'd64;

    // ------------------------------------------------------------------------
    // General counters & registers
    // ------------------------------------------------------------------------
    reg [9:0]  q_ld_cnt;
    reg [9:0]  q_ld_total;
    reg [9:0]  q_ld_wr_idx;
    reg        q_ld_active_r;
    reg        sram_rd_en_r;
    reg        q_ld_pending;
    reg [ACT_AW-1:0] sram_rd_addr_r;

    // Page-table loader registers
    reg        ptab_sel_r;      // 0=K, 1=V
    reg [6:0]  ptab_num_pages;  // 1..64
    reg [6:0]  ptab_pages_rem_r;
    reg [4:0]  ptab_num_beats;  // 1..16
    reg [4:0]  ptab_beat_cnt;
    reg [1:0]  ptab_sub;
    reg        ptab_beat_last_r;
    reg [127:0] ptab_beat_r;
    reg        ptab_rd_wait_r;
    reg        ptab_rd_cap_r;
    reg        ptab_wr_active_r;
    reg        ptab_adv_r;

    reg [7:0]  exp_beat_cnt;
    reg [1:0]  exp_wr_sub;
    reg [127:0] exp_beat_r;

    reg [11:0] init_rem_r;
    reg [10:0] init_acc_idx_r;
    reg        init_rem_active_r;
    reg        init_rem_done_r;
    reg [7:0]  init_ml_rem_r;
    reg        init_ml_done_r;
    reg [7:0]  init_ml_idx_r;
    reg [11:0] init_rem_cfg_r;
    reg [7:0]  init_ml_cfg_r;

    reg [1:0]  ks_phase;
    reg signed [31:0] ks_sa_r;
    reg signed [31:0] ks_tm_r;
    reg [15:0]        ks_tm_we_r;
    reg               b1_mvalid_r;
    reg signed [31:0] b1_tmax_r;
    reg signed [31:0] b1_mreg_r;
    reg               b1_gt_r;
    reg signed [31:0] b1_diff_r;

    reg [12:0] macro_start;
    reg [12:0] macro_end;
    reg        macro_more_r;
    reg [6:0]  macro_len;
    reg [31:0] macro_k_addr;
    reg [31:0] macro_v_addr;
    reg        mq_pass_r;          // 0=Pass1 macro-max, 1=Pass2 P+V
    reg        macro_single_sub_r; // 1 when whole macro fits in 1 sub-tile (<=16, 1 page)
    reg [7:0]  q_tm_valid_vec;

    reg [12:0] tile_start;
    reg [12:0] rem_len_r;
    reg [6:0]  pg_rem_r;
    reg [6:0]  cur_tlen;
    reg [6:0]  cur_tlen_m1_r;
    reg [5:0]  words_per_head_m1_r;
    reg        tile_more_r;
    reg [31:0] tile_k_addr;
    reg [31:0] tile_v_addr;
    reg [31:0] tile_kv_bytes;
    reg [5:0]  pg_idx_r;
    reg [11:0] pg_off_beats_r;
    reg [23:0] cur_tile_beats;

    // Shared kv_tile_buf pointers (MQ mode)
    reg [1:0]  kv_phase_r;     // 0=K(Pass0), 1=K(Pass1), 2=V(Pass1)
    reg [9:0]  kv_wr_idx;
    reg [10:0] kv_wr_rem_r;
    reg [9:0]  kv_row_base;
    reg        kv_rd_pend_r;
    reg        kv_rd_cap_r;

    // Multi-query outer-loop state
    reg [2:0]  cur_q;
    reg [2:0]  nq_m1_eff_r;
    reg        cur_q_last_r;
    reg [9:0]  q_chunk_base;
    reg [10:0] q_acc_base;
    reg [15:0] q_tile_mask;
    reg        q_tm_valid_r;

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
    reg [4:0]  aux_h;
    reg        aux_pend;
    reg [4:0]  aux_h_d1;

    // Step B1 / Rescale state
    reg [15:0] alpha_r;
    reg [10:0] head_acc_base;
    reg [5:0]  resc_w;
    reg signed [39:0] cap_a0, cap_a1, cap_a2, cap_a3;
    reg signed [39:0] resc_new0, resc_new1, resc_new2, resc_new3;
    reg [3:0]  mac_step;

    // Step B2 (P-compute) state
    reg [6:0]  p_t;
    reg [4:0]  p_h;
    reg        p_iss_done;
    reg        p_st_v;
    reg        p_st_masked;
    reg [10:0] p_st_th;
    reg        p_st_v2;
    reg        p_st_masked2;
    reg [10:0] p_st_th2;
    reg [31:0] p_st_data2;
    reg signed [31:0] p_m_r2;
    reg        p_exp_v;
    reg        p_exp_masked;
    reg        p_exp_in_range;
    reg [10:0] p_exp_th;
    reg        p_exp_v2;
    reg        p_exp_masked2;
    reg        p_exp_in_range2;
    (* max_fanout = 8 *) reg [10:0] p_exp_th2;
    (* max_fanout = 4 *) reg        p_exp_v3;
    (* max_fanout = 4 *) reg        p_exp_masked3;
    (* max_fanout = 4 *) reg [3:0]  p_exp_h3;
    reg        p_exp_v4;
    reg        p_exp_masked4;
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
    reg [3:0]  fin_byte_cnt;
    reg [127:0] fin_beat_r;
    reg [ACT_AW-1:0] fin_wr_addr;
    reg [13:0] fin_out_cnt;
    reg [13:0] fin_total_elems;

    assign sram_rd_en_o   = sram_rd_en_r;
    assign sram_rd_addr_o = sram_rd_addr_r;

    // ------------------------------------------------------------------------
    // Shared requant_pipe (META_W=13: [12]=finalize, [11]=masked, [10:0]=pt_addr)
    // ------------------------------------------------------------------------
    reg               rq_in_valid;
    reg signed [31:0] rq_in_x;
    reg signed [31:0] rq_in_m;
    reg [31:0]        rq_in_s;
    reg [12:0]        rq_in_meta;
    wire              rq_out_valid;
    wire signed [31:0] rq_out_x;
    wire [12:0]       rq_out_meta;

    requant_pipe #(
        .META_W(13)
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
    // H5a: 4-Lane Parallel DSP48E1 (25x18) MAC for Rescale & Finalize
    // ------------------------------------------------------------------------
    (* use_dsp = "yes" *)     reg signed [42:0] mac_p0, mac_p1, mac_p2, mac_p3;
    (* dont_touch = "true" *) reg signed [24:0] mac_a0, mac_a1, mac_a2, mac_a3;
    (* dont_touch = "true" *) reg signed [17:0] mac_b0, mac_b1, mac_b2, mac_b3;
    reg [2:0]         mac_shift_sel; // 0:<<0, 1:<<16, 2:<<32, 3:<<48
    reg [2:0]         mac_shift_d1;
    reg signed [63:0] mac_acc64_0, mac_acc64_1, mac_acc64_2, mac_acc64_3;
    reg signed [63:0] mac_fsum_r0, mac_fsum_r1, mac_fsum_r2, mac_fsum_r3;
    reg signed [63:0] resc_rnd_r;
    reg signed [31:0] fin_norm_r0, fin_norm_r1, fin_norm_r2, fin_norm_r3;

    function signed [63:0] mac_ext_fn;
        input signed [42:0] p;
        input [2:0] sel;
        begin
            case (sel)
                3'd0:    mac_ext_fn = {{21{p[42]}}, p};
                3'd1:    mac_ext_fn = {{5{p[42]}},  p, 16'd0};
                3'd2:    mac_ext_fn = {p[31:0], 32'd0};
                default: mac_ext_fn = {p[15:0], 48'd0};
            endcase
        end
    endfunction

    wire signed [63:0] mac_fsum_0 = mac_acc64_0 + mac_ext_fn(mac_p0, mac_shift_d1);
    wire signed [63:0] mac_fsum_1 = mac_acc64_1 + mac_ext_fn(mac_p1, mac_shift_d1);
    wire signed [63:0] mac_fsum_2 = mac_acc64_2 + mac_ext_fn(mac_p2, mac_shift_d1);
    wire signed [63:0] mac_fsum_3 = mac_acc64_3 + mac_ext_fn(mac_p3, mac_shift_d1);

    wire signed [63:0] resc_rnd_0 = $signed(mac_fsum_r0) + 64'sd16384;
    wire signed [63:0] resc_rnd_1 = $signed(mac_fsum_r1) + 64'sd16384;
    wire signed [63:0] resc_rnd_2 = $signed(mac_fsum_r2) + 64'sd16384;
    wire signed [63:0] resc_rnd_3 = $signed(mac_fsum_r3) + 64'sd16384;

    wire [63:0] norm_rnd_0 = mac_fsum_r0 + 64'h0000_0000_8000_0000;
    wire [63:0] norm_rnd_1 = mac_fsum_r1 + 64'h0000_0000_8000_0000;
    wire [63:0] norm_rnd_2 = mac_fsum_r2 + 64'h0000_0000_8000_0000;
    wire [63:0] norm_rnd_3 = mac_fsum_r3 + 64'h0000_0000_8000_0000;

    // ------------------------------------------------------------------------
    // Distributed RAM read helpers (current {cur_q, h})
    // ------------------------------------------------------------------------
    wire [6:0]         ml_aux_idx = {cur_q, aux_h[3:0]};
    wire [6:0]         ml_p_idx   = {cur_q, p_st_th[3:0]};
    wire [6:0]         ml_h3_idx  = {cur_q, p_exp_h3};
    wire [6:0]         ml_h4_idx  = {cur_q, p_exp_h4};

    wire signed [31:0] m_aux_rd   = m_reg[ml_aux_idx];
    wire signed [31:0] tm_aux_rd  = tm_arr[ml_aux_idx];
    wire signed [31:0] m_p_rd     = m_reg[ml_p_idx];
    wire        [15:0] l_lo_aux   = l_lo[ml_aux_idx];
    wire        [15:0] l_hi_aux   = l_hi[ml_aux_idx];
    wire        [15:0] l_lo_h3    = l_lo[ml_h3_idx];
    wire        [15:0] l_hi_h4    = l_hi[ml_h4_idx];

    wire [31:0] k_ptab_rd = k_ptab[pg_idx_r];
    wire [31:0] v_ptab_rd = v_ptab[pg_idx_r];

    // ------------------------------------------------------------------------
    // K-Pass 5-stage balanced 8-lane dot product (sync BRAM read for Q)
    // ------------------------------------------------------------------------
    wire [3:0]  cur_h    = kh_base_h[3:0] + m_r[3:0];
    wire [9:0]  q_rd_idx = q_chunk_base + {3'd0, cur_q_base} + {5'd0, cur_c};
    wire [63:0] k_rd_val = half_r ? kv_beat_r[127:64] : kv_beat_r[63:0];

    reg        k_v_s0;
    reg [3:0]  k_h_s0;
    reg        k_first_s0;
    reg        k_qodd_s0;
    reg [63:0] k_val_s0;

    reg        k_v_s0b;
    reg [3:0]  k_h_s0b;
    reg        k_first_s0b;
    reg [63:0] k_q_s0b;
    reg [63:0] k_val_s0b;

    reg               k_v_s1;
    reg [3:0]         k_h_s1;
    reg               k_first_s1;
    (* use_dsp = "yes" *) reg signed [15:0] k_prod_s1 [0:7];

    reg               k_v_s2;
    reg [3:0]         k_h_s2;
    reg               k_first_s2;
    reg signed [17:0] k_sum4_a_s2;
    reg signed [17:0] k_sum4_b_s2;

    reg               k_v_s3;
    reg [3:0]         k_h_s3;
    reg               k_first_s3;
    reg signed [18:0] k_sum8_s3;

    reg               k_v_s4;
    reg [3:0]         k_h_s4;
    reg               k_first_s4;
    reg signed [3:0]  k_hi_delta_s4;

    wire [15:0]        sa_lo_k_rd  = score_acc_lo[k_h_s3];
    wire signed [15:0] sa_hi_k_rd  = score_acc_hi[k_h_s4];
    wire [15:0]        sa_lo_st_rd = score_acc_lo[aux_h[3:0]];
    wire signed [15:0] sa_hi_st_rd = score_acc_hi[aux_h[3:0]];
    wire signed [31:0] sa_aux_rd   = {sa_hi_st_rd, sa_lo_st_rd};
    wire [16:0]        k_lo_sum_w  = {1'b0, (k_first_s3 ? 16'd0 : sa_lo_k_rd)} + {1'b0, k_sum8_s3[15:0]};
    wire signed [3:0]  k_hi_del_w  = $signed({k_sum8_s3[18], k_sum8_s3[18:16]}) + $signed({3'd0, k_lo_sum_w[16]});
    wire signed [15:0] k_hi_new_w  = (k_first_s4 ? 16'sd0 : sa_hi_k_rd) + {{12{k_hi_delta_s4[3]}}, k_hi_delta_s4};

    always @(posedge clk) begin
        if (k_v_s3) score_acc_lo[k_h_s3] <= k_lo_sum_w[15:0];
        if (k_v_s4) score_acc_hi[k_h_s4] <= k_hi_new_w;
    end

    // ------------------------------------------------------------------------
    // V-Pass 2-stage RMW pipeline (4 x 17x8 signed DSP multiplies)
    // ------------------------------------------------------------------------
    reg  [10:0] proc_addr_v;
    wire [31:0] cur_v4 = kv_beat_r[32*sub_r +: 32];

    reg               v_s1;
    reg [10:0]        v_waddr_s1;
    reg signed [16:0] v_prob_s1;
    reg [31:0]        v_v4_s1;

    reg               v_s2;
    reg [10:0]        v_waddr_s2;
    reg signed [39:0] v_acc0_s2, v_acc1_s2, v_acc2_s2, v_acc3_s2;
    (* use_dsp = "yes" *) reg signed [24:0] v_prod0_s2, v_prod1_s2, v_prod2_s2, v_prod3_s2;

    reg               v_s3;
    reg [10:0]        v_waddr_s3;
    (* use_dsp = "no" *) reg signed [39:0] v_sum0_s3, v_sum1_s3, v_sum2_s3, v_sum3_s3;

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

    wire       q_wr_en   = (state == ST_LOAD_Q) && q_ld_pending;
    wire [8:0] q_wr_addr = q_ld_wr_idx[8:0];
    wire       q_rd_en   = (state == ST_K_PROC);
    wire [8:0] q_rd_addr = q_rd_idx[9:1];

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

    wire       st_wr_en   = (state == ST_K_STORE) && (ks_phase == 2'd0) && (aux_h < num_heads_i);
    wire [9:0] st_wr_addr = {cur_t[5:0], aux_h[3:0]};
    wire       st_rd_en   = (state == ST_B2_PCOMP) && !p_iss_done;
    wire [9:0] st_rd_addr = {p_t[5:0], p_h[3:0]};

    always @(posedge clk) begin
        if (st_wr_en) begin
            score_tile[st_wr_addr] <= sa_aux_rd;
        end
        if (st_rd_en) begin
            st_rd_q <= score_tile[st_rd_addr];
        end
    end

    wire [10:0] p_iss_pt_addr = is_mq_i ? {cur_q, p_t[3:0], p_h[3:0]} : {1'b0, p_t[5:0], p_h[3:0]};
    wire        pt_wr_en      = p_exp_v2;
    wire [10:0] pt_wr_addr    = p_exp_th2;
    wire [15:0] pt_wr_data    = (p_exp_masked2 || !p_exp_in_range2) ? 16'd0 : exp_rd_q2;
    wire        pt_rd_en      = (state == ST_V_LOAD_P) && (aux_h < num_heads_i);
    wire [10:0] pt_rd_addr    = is_mq_i ? {cur_q, cur_t[3:0], aux_h[3:0]} : {1'b0, cur_t[5:0], aux_h[3:0]};

    always @(posedge clk) begin
        if (pt_wr_en) begin
            p_tile[pt_wr_addr] <= pt_wr_data;
        end
        if (pt_rd_en) begin
            pt_rd_q <= p_tile[pt_rd_addr];
        end
    end

    // Shared K/V tile buffer (MQ mode only)
    wire       kv_wr_en   = (state == ST_KV_LOAD) && rd_out_valid_i;
    wire       kv_rd_en   = is_mq_i && ((state == ST_K_WAIT) || (state == ST_V_WAIT)) && !kv_rd_pend_r && !kv_rd_cap_r;
    wire [9:0] kv_rd_addr = kv_row_base + {3'd0, cur_kv_beat};

    always @(posedge clk) begin
        if (kv_wr_en) begin
            kv_b0[kv_wr_idx] <= rd_out_data_i[31:0];
            kv_b1[kv_wr_idx] <= rd_out_data_i[63:32];
            kv_b2[kv_wr_idx] <= rd_out_data_i[95:64];
            kv_b3[kv_wr_idx] <= rd_out_data_i[127:96];
        end
        if (kv_rd_en) begin
            kv_b0_q <= kv_b0[kv_rd_addr];
            kv_b1_q <= kv_b1[kv_rd_addr];
            kv_b2_q <= kv_b2[kv_rd_addr];
            kv_b3_q <= kv_b3[kv_rd_addr];
        end
    end

    // Mux acc_b0..b3 read/write ports cleanly across mutually exclusive states
    reg               acc_rd_en;
    reg [10:0]        acc_rd_addr;
    reg               acc_wr_en;
    reg [10:0]        acc_wr_addr;
    reg signed [39:0] acc_wr0, acc_wr1, acc_wr2, acc_wr3;

    always @(*) begin
        acc_rd_en   = 1'b0;
        acc_rd_addr = 11'd0;
        acc_wr_en   = 1'b0;
        acc_wr_addr = 11'd0;
        acc_wr0     = 40'sd0;
        acc_wr1     = 40'sd0;
        acc_wr2     = 40'sd0;
        acc_wr3     = 40'sd0;

        case (state)
            ST_INIT_ZERO: begin
                if (init_rem_active_r) begin
                    acc_wr_en   = 1'b1;
                    acc_wr_addr = init_acc_idx_r;
                end
            end
            ST_B1_RESC_RD: begin
                acc_rd_en   = 1'b1;
                acc_rd_addr = head_acc_base + {5'd0, resc_w};
            end
            ST_B1_RESC_WR: begin
                acc_wr_en   = 1'b1;
                acc_wr_addr = head_acc_base + {5'd0, resc_w};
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
                acc_rd_addr = head_acc_base + {5'd0, fin_w};
            end
            default: begin
            end
        endcase

        if (v_s3) begin
            acc_wr_en   = 1'b1;
            acc_wr_addr = v_waddr_s3;
            acc_wr0     = v_sum0_s3;
            acc_wr1     = v_sum1_s3;
            acc_wr2     = v_sum2_s3;
            acc_wr3     = v_sum3_s3;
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

    // Single write port for distributed RAMs (m_reg, tm_arr, l_lo, l_hi)
    reg               m_we;
    reg [6:0]         m_waddr;
    reg signed [31:0] m_wdata;
    reg               tm_we;
    reg [6:0]         tm_waddr;
    reg signed [31:0] tm_wdata;
    reg               l_lo_we;
    reg [6:0]         l_lo_waddr;
    reg [15:0]        l_lo_wdata;
    reg               l_hi_we;
    reg [6:0]         l_hi_waddr;
    reg [15:0]        l_hi_wdata;

    wire [16:0] l_lo_sum_w = {1'b0, l_lo_h3} + {1'b0, pt_wr_data_r};

    always @(*) begin
        m_we       = 1'b0;
        m_waddr    = 7'd0;
        m_wdata    = 32'sd0;
        tm_we      = 1'b0;
        tm_waddr   = 7'd0;
        tm_wdata   = 32'sd0;
        l_lo_we    = 1'b0;
        l_lo_waddr = 7'd0;
        l_lo_wdata = 16'd0;
        l_hi_we    = 1'b0;
        l_hi_waddr = 7'd0;
        l_hi_wdata = 16'd0;

        if (state == ST_INIT_ZERO && init_ml_rem_r != 8'd0) begin
            m_we       = 1'b1;
            m_waddr    = init_ml_idx_r[6:0];
            m_wdata    = 32'sd0;
            tm_we      = 1'b1;
            tm_waddr   = init_ml_idx_r[6:0];
            tm_wdata   = 32'sd0;
            l_lo_we    = 1'b1;
            l_lo_waddr = init_ml_idx_r[6:0];
            l_lo_wdata = 16'd0;
            l_hi_we    = 1'b1;
            l_hi_waddr = init_ml_idx_r[6:0];
            l_hi_wdata = 16'd0;
        end else begin
            if (is_mq_i && !mq_pass_r && ks_tm_we_r[aux_h[3:0]]) begin
                tm_we    = 1'b1;
                tm_waddr = ml_aux_idx;
                tm_wdata = ks_sa_r;
            end
            if (state == ST_B1_HEAD3 && (!b1_mvalid_r || b1_gt_r)) begin
                m_we    = 1'b1;
                m_waddr = ml_aux_idx;
                m_wdata = b1_tmax_r;
            end
            if (state == ST_B1_RESCALE_L && mac_step == 4'd5) begin
                l_lo_we    = 1'b1;
                l_lo_waddr = ml_aux_idx;
                l_lo_wdata = resc_rnd_r[30:15];
                l_hi_we    = 1'b1;
                l_hi_waddr = ml_aux_idx;
                l_hi_wdata = resc_rnd_r[46:31];
            end else begin
                if (p_exp_v3 && !p_exp_masked3) begin
                    l_lo_we    = 1'b1;
                    l_lo_waddr = ml_h3_idx;
                    l_lo_wdata = l_lo_sum_w[15:0];
                end
                if (p_exp_v4 && !p_exp_masked4) begin
                    l_hi_we    = 1'b1;
                    l_hi_waddr = ml_h4_idx;
                    l_hi_wdata = l_hi_h4 + {15'd0, p_exp_c4};
                end
            end
        end
    end

    always @(posedge clk) begin
        if (m_we)    m_reg[m_waddr] <= m_wdata;
        if (tm_we)   tm_arr[tm_waddr] <= tm_wdata;
        if (l_lo_we) l_lo[l_lo_waddr] <= l_lo_wdata;
        if (l_hi_we) l_hi[l_hi_waddr] <= l_hi_wdata;
    end

    // Page table write port (distributed RAM) — ptab_beat_r shifts right 32b/cycle (no 4:1 mux)
    wire [5:0]  ptab_wr_idx    = {ptab_beat_cnt[3:0], ptab_sub};
    wire [31:0] ptab_wr_word   = ptab_beat_r[31:0];
    wire        ptab_wr_valid  = (state == ST_PTAB_LOAD) && ptab_wr_active_r && (ptab_pages_rem_r != 7'd0);
    wire        ptab_entry_bad = ptab_wr_valid && (ptab_wr_word[3:0] != 4'd0);

    always @(posedge clk) begin
        if (ptab_wr_valid && !ptab_entry_bad) begin
            if (!ptab_sel_r) k_ptab[ptab_wr_idx] <= ptab_wr_word;
            else             v_ptab[ptab_wr_idx] <= ptab_wr_word;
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
        if (rq_out_valid && !rq_out_meta[12]) begin
            exp_rd_en   = 1'b1;
            exp_rd_addr = rq_out_x[31] ? 10'd0 : rq_out_x[9:0];
        end
    end

    // Saturation helper (matches FixedPoint.hpp sat8: [-127, 127])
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

    // Causal / 28-bit strict-lower-triangle speculative tree mask helper
    function mask_allowed_fn;
        input [2:0]  q;
        input [12:0] k_pos;
        input        causal_tail;
        input [12:0] c_start;
        input        use_tree;
        input [27:0] tmask;
        reg [3:0] kl;
        reg [4:0] bit_idx;
        begin
            if (!causal_tail || (k_pos < c_start)) begin
                mask_allowed_fn = 1'b1;
            end else begin
                kl = k_pos - c_start;
                if (kl == {1'b0, q}) begin
                    mask_allowed_fn = 1'b1;
                end else if (kl > {1'b0, q}) begin
                    mask_allowed_fn = 1'b0;
                end else if (!use_tree) begin
                    mask_allowed_fn = 1'b1;
                end else begin
                    case (q)
                        3'd1:    bit_idx = 5'd0;
                        3'd2:    bit_idx = 5'd1 + {2'd0, kl[2:0]};
                        3'd3:    bit_idx = 5'd3 + {2'd0, kl[2:0]};
                        3'd4:    bit_idx = 5'd6 + {2'd0, kl[2:0]};
                        3'd5:    bit_idx = 5'd10 + {2'd0, kl[2:0]};
                        3'd6:    bit_idx = 5'd15 + {2'd0, kl[2:0]};
                        default: bit_idx = 5'd21 + {2'd0, kl[2:0]};
                    endcase
                    mask_allowed_fn = tmask[bit_idx];
                end
            end
        end
    endfunction

    // Combinational tile-length helpers
    wire [12:0] macro_rem_w = block_len_i - macro_start;
    wire [6:0]  next_mlen   = (macro_rem_w > 13'd64) ? 7'd64 : macro_rem_w[6:0];
    wire [12:0] rem_len     = (is_mq_i ? macro_end : block_len_i) - tile_start;
    wire [5:0]  cur_pg_idx  = tile_start >> page_shift;
    wire [5:0]  cur_pg_off  = tile_start[5:0] & page_mask;
    wire [6:0]  cur_pg_rem  = page_len - {1'b0, cur_pg_off};
    wire [12:0] max_tlen_w  = is_mq_i ? 13'd16 : 13'd64;
    wire [12:0] rem_cap_w   = (rem_len_r > max_tlen_w) ? max_tlen_w : rem_len_r;
    wire [12:0] pg_cap_w    = (paged_mode_i && ({6'd0, pg_rem_r} < rem_cap_w)) ? {6'd0, pg_rem_r} : rem_cap_w;
    wire [6:0]  next_tlen   = pg_cap_w[6:0];

    wire [16:0] bl_plus_pm  = {4'd0, block_len_i} + {11'd0, page_mask};
    wire [10:0] np_calc     = bl_plus_pm >> page_shift;
    wire [6:0]  np_calc_w   = np_calc[6:0];
    wire [7:0]  np_p3       = {1'b0, np_calc_w} + 8'd3;

    wire signed [31:0] diff_p        = $signed(p_m_r2) - $signed(p_st_data2);
    wire [32:0]        div_rem_shift = {div_rem[31:0], div_num[47]};
    wire [7:0]         fin_sat_byte  = sat8_fn(rq_out_x);

    wire [15:0] q_tile_mask_c;
    genvar gt;
    generate
        for (gt = 0; gt < 16; gt = gt + 1) begin : gen_qmask
            assign q_tile_mask_c[gt] = ({1'b0, gt[5:0]} < cur_tlen) &&
                                       mask_allowed_fn(cur_q, tile_start + gt[12:0], causal_tail_i, causal_start_r,
                                                       use_tree_mask_i, tree_mask_i);
        end
    endgenerate

    integer i;
    reg signed [7:0] qa, kb, vb;

    always @(posedge clk) begin
        if (!rst_n) begin
            state               <= ST_IDLE;
            done_o              <= 1'b0;
            err_o               <= 1'b0;
            bad_o               <= 1'b0;
            rd_busy_r           <= 1'b0;
            sram_wr_en_o        <= 1'b0;
            sram_wr_addr_o      <= {ACT_AW{1'b0}};
            sram_wr_data_o      <= 128'd0;
            rd_cmd_valid_o      <= 1'b0;
            rd_cmd_addr_o       <= 32'd0;
            rd_cmd_row_beats_o  <= 24'd0;
            exp_cache_valid     <= 1'b0;
            exp_cache_ddr       <= 32'd0;
            exp_cache_hit_r     <= 1'b0;
            m_valid             <= 128'd0;
            q_ld_cnt            <= 10'd0;
            q_ld_total          <= 10'd0;
            q_ld_wr_idx         <= 10'd0;
            q_ld_active_r       <= 1'b0;
            sram_rd_en_r        <= 1'b0;
            q_ld_pending        <= 1'b0;
            sram_rd_addr_r      <= {ACT_AW{1'b0}};
            ptab_sel_r          <= 1'b0;
            ptab_num_pages      <= 7'd0;
            ptab_pages_rem_r    <= 7'd0;
            ptab_num_beats      <= 5'd0;
            ptab_beat_cnt       <= 5'd0;
            ptab_sub            <= 2'd0;
            ptab_beat_last_r    <= 1'b0;
            causal_start_r      <= 13'd0;
            cur_t_last_r        <= 1'b0;
            ptab_beat_r         <= 128'd0;
            ptab_rd_wait_r      <= 1'b0;
            ptab_rd_cap_r       <= 1'b0;
            ptab_wr_active_r    <= 1'b0;
            ptab_adv_r          <= 1'b0;
            exp_beat_cnt        <= 8'd0;
            exp_wr_sub          <= 2'd0;
            exp_beat_r          <= 128'd0;
            exp_wr_active       <= 1'b0;
            init_rem_r          <= 12'd0;
            init_acc_idx_r      <= 11'd0;
            init_rem_active_r   <= 1'b0;
            init_rem_done_r     <= 1'b1;
            init_ml_rem_r       <= 8'd0;
            init_ml_done_r      <= 1'b1;
            init_ml_idx_r       <= 8'd0;
            init_rem_cfg_r      <= 12'd0;
            init_ml_cfg_r       <= 8'd0;
            ks_phase            <= 2'd0;
            ks_sa_r             <= 32'sd0;
            ks_tm_r             <= 32'sd0;
            ks_tm_we_r          <= 16'd0;
            b1_mvalid_r         <= 1'b0;
            b1_tmax_r           <= 32'sd0;
            b1_mreg_r           <= 32'sd0;
            b1_gt_r             <= 1'b0;
            b1_diff_r           <= 32'sd0;
            macro_start         <= 13'd0;
            macro_end           <= 13'd0;
            macro_more_r        <= 1'b0;
            macro_len           <= 7'd0;
            macro_k_addr        <= 32'd0;
            macro_v_addr        <= 32'd0;
            mq_pass_r           <= 1'b0;
            macro_single_sub_r  <= 1'b0;
            q_tm_valid_vec      <= 8'd0;
            tile_start          <= 13'd0;
            rem_len_r           <= 13'd0;
            pg_rem_r            <= 7'd0;
            cur_tlen            <= 7'd0;
            cur_tlen_m1_r       <= 7'd0;
            words_per_head_m1_r <= 6'd0;
            tile_more_r         <= 1'b0;
            tile_k_addr         <= 32'd0;
            tile_v_addr         <= 32'd0;
            tile_kv_bytes       <= 32'd0;
            pg_idx_r            <= 6'd0;
            pg_off_beats_r      <= 12'd0;
            cur_tile_beats      <= 24'd0;
            kv_phase_r          <= 2'd0;
            kv_wr_idx           <= 10'd0;
            kv_wr_rem_r         <= 11'd0;
            kv_row_base         <= 10'd0;
            kv_rd_pend_r        <= 1'b0;
            kv_rd_cap_r         <= 1'b0;
            cur_q               <= 3'd0;
            nq_m1_eff_r         <= 3'd0;
            cur_q_last_r        <= 1'b1;
            q_chunk_base        <= 10'd0;
            q_acc_base          <= 11'd0;
            q_tile_mask         <= 16'd0;
            q_tm_valid_r        <= 1'b0;
            cur_t               <= 7'd0;
            cur_kv_beat         <= 7'd0;
            kv_beat_r           <= 128'd0;
            half_r              <= 1'b0;
            sub_r               <= 2'd0;
            m_r                 <= 5'd0;
            cur_kh              <= 5'd0;
            cur_c               <= 5'd0;
            kh_base_h           <= 5'd0;
            kh_q_base           <= 7'd0;
            cur_q_base          <= 7'd0;
            row_last_beat       <= 1'b0;
            drain_cnt           <= 3'd0;
            aux_h               <= 5'd0;
            aux_pend            <= 1'b0;
            aux_h_d1            <= 5'd0;
            alpha_r             <= 16'd0;
            head_acc_base       <= 11'd0;
            resc_w              <= 6'd0;
            cap_a0              <= 40'sd0;
            cap_a1              <= 40'sd0;
            cap_a2              <= 40'sd0;
            cap_a3              <= 40'sd0;
            resc_new0           <= 40'sd0;
            resc_new1           <= 40'sd0;
            resc_new2           <= 40'sd0;
            resc_new3           <= 40'sd0;
            mac_step            <= 4'd0;
            mac_p0              <= 43'sd0;
            mac_p1              <= 43'sd0;
            mac_p2              <= 43'sd0;
            mac_p3              <= 43'sd0;
            mac_a0              <= 25'sd0;
            mac_a1              <= 25'sd0;
            mac_a2              <= 25'sd0;
            mac_a3              <= 25'sd0;
            mac_b0              <= 18'sd0;
            mac_b1              <= 18'sd0;
            mac_b2              <= 18'sd0;
            mac_b3              <= 18'sd0;
            mac_shift_sel       <= 3'd0;
            mac_shift_d1        <= 3'd0;
            mac_acc64_0         <= 64'sd0;
            mac_acc64_1         <= 64'sd0;
            mac_acc64_2         <= 64'sd0;
            mac_acc64_3         <= 64'sd0;
            mac_fsum_r0         <= 64'sd0;
            mac_fsum_r1         <= 64'sd0;
            mac_fsum_r2         <= 64'sd0;
            mac_fsum_r3         <= 64'sd0;
            resc_rnd_r          <= 64'sd0;
            fin_norm_r0         <= 32'sd0;
            fin_norm_r1         <= 32'sd0;
            fin_norm_r2         <= 32'sd0;
            fin_norm_r3         <= 32'sd0;
            p_t                 <= 7'd0;
            p_h                 <= 5'd0;
            p_iss_done          <= 1'b0;
            p_st_v              <= 1'b0;
            p_st_masked         <= 1'b0;
            p_st_th             <= 11'd0;
            p_st_v2             <= 1'b0;
            p_st_masked2        <= 1'b0;
            p_st_th2            <= 11'd0;
            p_st_data2          <= 32'd0;
            p_m_r2              <= 32'sd0;
            p_exp_v             <= 1'b0;
            p_exp_masked        <= 1'b0;
            p_exp_in_range      <= 1'b0;
            p_exp_th            <= 11'd0;
            p_exp_v2            <= 1'b0;
            p_exp_masked2       <= 1'b0;
            p_exp_in_range2     <= 1'b0;
            p_exp_th2           <= 11'd0;
            p_exp_v3            <= 1'b0;
            p_exp_masked3       <= 1'b0;
            p_exp_h3            <= 4'd0;
            p_exp_v4            <= 1'b0;
            p_exp_masked4       <= 1'b0;
            p_exp_h4            <= 4'd0;
            p_exp_c4            <= 1'b0;
            pt_wr_data_r        <= 16'd0;
            fin_rq_v_r          <= 1'b0;
            fin_sat_byte_r      <= 8'd0;
            exp_rd_q2           <= 16'd0;
            p_done_cnt          <= 11'd0;
            p_total             <= 11'd0;
            fin_l_r             <= 32'd0;
            div_num             <= 48'd0;
            div_den             <= 32'd0;
            div_rem             <= 32'd0;
            div_rem_sh_r        <= 33'd0;
            div_sub_r           <= 33'd0;
            div_q               <= 48'd0;
            div_cnt             <= 6'd0;
            inv_l_r             <= 48'd0;
            fin_w               <= 6'd0;
            fin_byte_cnt        <= 4'd0;
            fin_beat_r          <= 128'd0;
            fin_wr_addr         <= {ACT_AW{1'b0}};
            fin_out_cnt         <= 14'd0;
            fin_total_elems     <= 14'd0;
            rq_in_valid         <= 1'b0;
            rq_in_x             <= 32'sd0;
            rq_in_m             <= 32'sd0;
            rq_in_s             <= 32'd0;
            rq_in_meta          <= 13'd0;
            k_v_s0              <= 1'b0;
            k_h_s0              <= 4'd0;
            k_first_s0          <= 1'b0;
            k_qodd_s0           <= 1'b0;
            k_val_s0            <= 64'd0;
            k_v_s0b             <= 1'b0;
            k_h_s0b             <= 4'd0;
            k_first_s0b         <= 1'b0;
            k_q_s0b             <= 64'd0;
            k_val_s0b           <= 64'd0;
            k_v_s1              <= 1'b0;
            k_h_s1              <= 4'd0;
            k_first_s1          <= 1'b0;
            k_v_s2              <= 1'b0;
            k_h_s2              <= 4'd0;
            k_first_s2          <= 1'b0;
            k_sum4_a_s2         <= 18'sd0;
            k_sum4_b_s2         <= 18'sd0;
            k_v_s3              <= 1'b0;
            k_h_s3              <= 4'd0;
            k_first_s3          <= 1'b0;
            k_sum8_s3           <= 19'sd0;
            k_v_s4              <= 1'b0;
            k_h_s4              <= 4'd0;
            k_first_s4          <= 1'b0;
            k_hi_delta_s4       <= 4'sd0;
            v_s1                <= 1'b0;
            v_waddr_s1          <= 11'd0;
            proc_addr_v         <= 11'd0;
            v_prob_s1           <= 17'sd0;
            v_v4_s1             <= 32'd0;
            v_s2                <= 1'b0;
            v_waddr_s2          <= 11'd0;
            v_acc0_s2           <= 40'sd0;
            v_acc1_s2           <= 40'sd0;
            v_acc2_s2           <= 40'sd0;
            v_acc3_s2           <= 40'sd0;
            v_prod0_s2          <= 25'sd0;
            v_prod1_s2          <= 25'sd0;
            v_prod2_s2          <= 25'sd0;
            v_prod3_s2          <= 25'sd0;
            v_s3                <= 1'b0;
            v_waddr_s3          <= 11'd0;
            v_sum0_s3           <= 40'sd0;
            v_sum1_s3           <= 40'sd0;
            v_sum2_s3           <= 40'sd0;
            v_sum3_s3           <= 40'sd0;
            for (i = 0; i < 8; i = i + 1) begin
                k_prod_s1[i] <= 16'sd0;
            end
            for (i = 0; i < 16; i = i + 1) begin
                tile_max[i]  <= 32'sd0;
                p_cur[i]     <= 16'd0;
            end
        end else begin
            // Defaults (unconditional rq_in_x/m/s prevents DSP48 CEA1/CEB1 fanout from mac_step)
            done_o       <= 1'b0;
            bad_o        <= 1'b0;
            rd_busy_r    <= rd_busy_i;
            sram_wr_en_o <= 1'b0;
            rq_in_valid  <= 1'b0;
            rq_in_x      <= 32'sd0;
            rq_in_m      <= 32'sd0;
            rq_in_s      <= 32'd0;
            p_st_v       <= 1'b0;
            p_st_v2      <= 1'b0;
            p_exp_v      <= 1'b0;
            p_exp_v2     <= 1'b0;
            p_exp_v3     <= 1'b0;
            p_exp_v4     <= 1'b0;
            fin_rq_v_r   <= 1'b0;
            v_s1         <= 1'b0;
            v_s2         <= 1'b0;
            v_s3         <= 1'b0;
            ks_tm_we_r   <= 16'd0;
            sram_rd_en_r <= 1'b0;

            // 4-lane DSP48E1 registered products
            mac_p0       <= mac_a0 * mac_b0;
            mac_p1       <= mac_a1 * mac_b1;
            mac_p2       <= mac_a2 * mac_b2;
            mac_p3       <= mac_a3 * mac_b3;
            mac_shift_d1 <= mac_shift_sel;

            for (i = 0; i < 16; i = i + 1) begin
                if (ks_tm_we_r[i])  tile_max[i]  <= ks_sa_r;
            end

            // ----------------------------------------------------------------
            // K-Pass 6-stage pipeline advance (split 16b lo/hi distributed RAM)
            // ----------------------------------------------------------------
            k_v_s0      <= 1'b0;
            k_v_s0b     <= k_v_s0;
            k_h_s0b     <= k_h_s0;
            k_first_s0b <= k_first_s0;
            if (k_v_s0) begin
                k_q_s0b   <= k_qodd_s0 ? q_odd_q : q_even_q;
                k_val_s0b <= k_val_s0;
            end

            k_v_s1     <= k_v_s0b;
            k_h_s1     <= k_h_s0b;
            k_first_s1 <= k_first_s0b;
            if (k_v_s0b) begin
                for (i = 0; i < 8; i = i + 1) begin
                    qa = k_q_s0b[8*i +: 8];
                    kb = k_val_s0b[8*i +: 8];
                    k_prod_s1[i] <= qa * kb;
                end
            end

            k_v_s2     <= k_v_s1;
            k_h_s2     <= k_h_s1;
            k_first_s2 <= k_first_s1;
            if (k_v_s1) begin
                k_sum4_a_s2 <= ($signed({{2{k_prod_s1[0][15]}}, k_prod_s1[0]}) + $signed({{2{k_prod_s1[1][15]}}, k_prod_s1[1]})) +
                               ($signed({{2{k_prod_s1[2][15]}}, k_prod_s1[2]}) + $signed({{2{k_prod_s1[3][15]}}, k_prod_s1[3]}));
                k_sum4_b_s2 <= ($signed({{2{k_prod_s1[4][15]}}, k_prod_s1[4]}) + $signed({{2{k_prod_s1[5][15]}}, k_prod_s1[5]})) +
                               ($signed({{2{k_prod_s1[6][15]}}, k_prod_s1[6]}) + $signed({{2{k_prod_s1[7][15]}}, k_prod_s1[7]}));
            end

            k_v_s3     <= k_v_s2;
            k_h_s3     <= k_h_s2;
            k_first_s3 <= k_first_s2;
            if (k_v_s2) begin
                k_sum8_s3 <= $signed({k_sum4_a_s2[17], k_sum4_a_s2}) + $signed({k_sum4_b_s2[17], k_sum4_b_s2});
            end

            k_v_s4     <= k_v_s3;
            k_h_s4     <= k_h_s3;
            k_first_s4 <= k_first_s3;
            if (k_v_s3) begin
                k_hi_delta_s4 <= k_hi_del_w;
            end

            // ----------------------------------------------------------------
            // V-Pass pipeline advance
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
            if (v_s2) begin
                v_s3       <= 1'b1;
                v_waddr_s3 <= v_waddr_s2;
                v_sum0_s3  <= v_acc0_s2 + {{15{v_prod0_s2[24]}}, v_prod0_s2};
                v_sum1_s3  <= v_acc1_s2 + {{15{v_prod1_s2[24]}}, v_prod1_s2};
                v_sum2_s3  <= v_acc2_s2 + {{15{v_prod2_s2[24]}}, v_prod2_s2};
                v_sum3_s3  <= v_acc3_s2 + {{15{v_prod3_s2[24]}}, v_prod3_s2};
            end

            // ----------------------------------------------------------------
            // P-compute output collector (masked entries force p=0, skip l add)
            // ----------------------------------------------------------------
            if (rq_out_valid && !rq_out_meta[12] && state == ST_B2_PCOMP) begin
                p_exp_v        <= 1'b1;
                p_exp_masked   <= rq_out_meta[11];
                p_exp_in_range <= rq_out_x[31] || (rq_out_x < 32'sd1024);
                p_exp_th       <= rq_out_meta[10:0];
            end
            if (p_exp_v) begin
                p_exp_v2        <= 1'b1;
                p_exp_masked2   <= p_exp_masked;
                p_exp_in_range2 <= p_exp_in_range;
                p_exp_th2       <= p_exp_th;
                exp_rd_q2       <= exp_rd_q;
            end
            if (p_exp_v2) begin
                p_exp_v3      <= 1'b1;
                p_exp_masked3 <= p_exp_masked2;
                p_exp_h3      <= p_exp_th2[3:0];
                pt_wr_data_r  <= pt_wr_data;
            end
            if (p_exp_v3) begin
                p_exp_v4      <= 1'b1;
                p_exp_masked4 <= p_exp_masked3;
                p_exp_h4      <= p_exp_h3;
                p_exp_c4      <= l_lo_sum_w[16];
            end
            if (p_exp_v4) begin
                p_done_cnt <= p_done_cnt + 11'd1;
            end

            // ----------------------------------------------------------------
            // Finalize output collector
            // ----------------------------------------------------------------
            fin_rq_v_r <= rq_out_valid && rq_out_meta[12];
            if (rq_out_valid && rq_out_meta[12]) begin
                fin_sat_byte_r <= fin_sat_byte;
            end
            if (fin_rq_v_r) begin
                fin_beat_r[{fin_byte_cnt, 3'd0} +: 8] <= fin_sat_byte_r;
                fin_out_cnt <= fin_out_cnt + 14'd1;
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
                        err_o           <= 1'b0;
                        bad_o           <= 1'b0;
                        q_ld_cnt        <= 10'd0;
                        q_ld_total      <= is_mq_i ? ({3'd0, dim_beats_i} * {6'd0, nq_val}) : {3'd0, dim_beats_i};
                        q_ld_wr_idx     <= 10'd0;
                        q_ld_active_r   <= (dim_beats_i != 7'd0);
                        sram_rd_en_r    <= (dim_beats_i != 7'd0);
                        q_ld_pending    <= 1'b0;
                        exp_cache_hit_r <= exp_cache_valid && (exp_cache_ddr == exp_lut_ddr_i);
                        sram_rd_addr_r  <= q_act_i[ACT_AW+3:4];
                        macro_start     <= 13'd0;
                        macro_k_addr    <= keys_ddr_i;
                        macro_v_addr    <= values_ddr_i;
                        tile_start      <= 13'd0;
                        tile_k_addr     <= keys_ddr_i;
                        tile_v_addr     <= values_ddr_i;
                        tile_kv_bytes   <= {15'd0, kv_row_beats_i, 10'd0}; // 64 * kv_row_beats * 16
                        cur_q           <= 3'd0;
                        nq_m1_eff_r     <= is_mq_i ? nq_m1_i : 3'd0;
                        cur_q_last_r    <= !(is_mq_i && (nq_m1_i != 3'd0));
                        q_chunk_base    <= 10'd0;
                        q_acc_base      <= 11'd0;
                        fin_wr_addr     <= out_act_i[ACT_AW+3:4];
                        fin_byte_cnt    <= 4'd0;
                        fin_out_cnt     <= 14'd0;
                        fin_total_elems <= is_mq_i ? ({3'd0, dim_elems} * {10'd0, nq_val}) : {3'd0, dim_elems};
                        init_rem_cfg_r  <= is_mq_i ? ({3'd0, dim_words_i} * {8'd0, nq_val}) : {3'd0, dim_words_i};
                        init_ml_cfg_r   <= is_mq_i ? {nq_val, 4'd0} : 8'd16;
                        causal_start_r  <= block_len_i - {9'd0, nq_val};
                        ptab_num_pages   <= np_calc_w;
                        ptab_pages_rem_r <= np_calc_w;
                        ptab_num_beats   <= np_p3[6:2];
                        ptab_beat_last_r <= (np_p3[6:2] <= 5'd1);
                        state            <= ST_LOAD_Q;
                    end
                end

                ST_LOAD_Q: begin
                    if (q_ld_pending) begin
                        q_ld_wr_idx <= q_ld_wr_idx + 10'd1;
                    end
                    if (q_ld_active_r) begin
                        q_ld_pending   <= 1'b1;
                        q_ld_cnt       <= q_ld_cnt + 10'd1;
                        q_ld_active_r  <= (q_ld_cnt + 10'd1 < q_ld_total);
                        sram_rd_en_r   <= (q_ld_cnt + 10'd1 < q_ld_total);
                        sram_rd_addr_r <= sram_rd_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                    end else begin
                        q_ld_pending <= 1'b0;
                        sram_rd_en_r <= 1'b0;
                        if (!q_ld_pending) begin
                            if (is_mq_i && paged_mode_i) begin
                                ptab_sel_r       <= 1'b0;
                                ptab_beat_cnt    <= 5'd0;
                                ptab_sub         <= 2'd0;
                                sram_rd_addr_r   <= k_ptab_act_i[ACT_AW+3:4];
                                sram_rd_en_r     <= 1'b1;
                                ptab_rd_wait_r   <= 1'b1;
                                ptab_rd_cap_r    <= 1'b0;
                                ptab_wr_active_r <= 1'b0;
                                ptab_adv_r       <= 1'b0;
                                state            <= ST_PTAB_LOAD;
                            end else if (exp_cache_hit_r) begin
                                init_rem_r        <= init_rem_cfg_r;
                                init_acc_idx_r    <= 11'd0;
                                init_rem_active_r <= (init_rem_cfg_r != 12'd0);
                                init_rem_done_r   <= (init_rem_cfg_r <= 12'd1);
                                init_ml_rem_r     <= init_ml_cfg_r;
                                init_ml_done_r    <= (init_ml_cfg_r <= 8'd1);
                                init_ml_idx_r     <= 8'd0;
                                state             <= first_block_i ? ST_INIT_ZERO : (is_mq_i ? ST_MACRO_SETUP : ST_TILE_SETUP);
                            end else begin
                                exp_cache_valid <= 1'b0;
                                state           <= ST_EXP_ISSUE;
                            end
                        end
                    end
                end

                ST_PTAB_LOAD: begin
                    if (ptab_rd_wait_r) begin
                        ptab_rd_wait_r <= 1'b0;
                        ptab_rd_cap_r  <= 1'b1;
                    end else if (ptab_rd_cap_r) begin
                        ptab_rd_cap_r    <= 1'b0;
                        ptab_beat_r      <= sram_rd_data_i;
                        ptab_sub         <= 2'd0;
                        ptab_wr_active_r <= 1'b1;
                    end else if (ptab_wr_active_r) begin
                        if (ptab_entry_bad) begin
                            ptab_wr_active_r <= 1'b0;
                            bad_o            <= 1'b1;
                            done_o           <= 1'b1;
                            state            <= ST_IDLE;
                        end else begin
                            if (ptab_pages_rem_r != 7'd0) begin
                                ptab_pages_rem_r <= ptab_pages_rem_r - 7'd1;
                            end
                            if (ptab_sub == 2'd3) begin
                                ptab_wr_active_r <= 1'b0;
                                ptab_sub         <= 2'd0;
                                ptab_adv_r       <= 1'b1;
                            end else begin
                                ptab_sub    <= ptab_sub + 2'd1;
                                ptab_beat_r <= {32'd0, ptab_beat_r[127:32]};
                            end
                        end
                    end else if (ptab_adv_r) begin
                        ptab_adv_r <= 1'b0;
                        if (ptab_beat_last_r) begin
                            if (!ptab_sel_r) begin
                                ptab_sel_r       <= 1'b1;
                                ptab_pages_rem_r <= ptab_num_pages;
                                ptab_beat_cnt    <= 5'd0;
                                ptab_beat_last_r <= (ptab_num_beats <= 5'd1);
                                sram_rd_addr_r   <= v_ptab_act_i[ACT_AW+3:4];
                                sram_rd_en_r     <= 1'b1;
                                ptab_rd_wait_r   <= 1'b1;
                                ptab_rd_cap_r    <= 1'b0;
                            end else if (exp_cache_hit_r) begin
                                init_rem_r        <= init_rem_cfg_r;
                                init_acc_idx_r    <= 11'd0;
                                init_rem_active_r <= (init_rem_cfg_r != 12'd0);
                                init_rem_done_r   <= (init_rem_cfg_r <= 12'd1);
                                init_ml_rem_r     <= init_ml_cfg_r;
                                init_ml_done_r    <= (init_ml_cfg_r <= 8'd1);
                                init_ml_idx_r     <= 8'd0;
                                state             <= first_block_i ? ST_INIT_ZERO : (is_mq_i ? ST_MACRO_SETUP : ST_TILE_SETUP);
                            end else begin
                                exp_cache_valid <= 1'b0;
                                state           <= ST_EXP_ISSUE;
                            end
                        end else begin
                            ptab_beat_cnt    <= ptab_beat_cnt + 5'd1;
                            ptab_beat_last_r <= (ptab_beat_cnt + 5'd2 >= ptab_num_beats);
                            sram_rd_addr_r   <= sram_rd_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                            sram_rd_en_r     <= 1'b1;
                            ptab_rd_wait_r   <= 1'b1;
                            ptab_rd_cap_r    <= 1'b0;
                        end
                    end
                end

                ST_EXP_ISSUE: begin
                    exp_beat_cnt  <= 8'd0;
                    exp_wr_sub    <= 2'd0;
                    exp_wr_active <= 1'b0;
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
                                rd_busy_r <= 1'b1;
                                state     <= ST_EXP_DRAIN;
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
                    if (!rd_busy_r) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else begin
                            exp_cache_valid   <= 1'b1;
                            exp_cache_ddr     <= exp_lut_ddr_i;
                            init_rem_r        <= init_rem_cfg_r;
                            init_acc_idx_r    <= 11'd0;
                            init_rem_active_r <= (init_rem_cfg_r != 12'd0);
                            init_rem_done_r   <= (init_rem_cfg_r <= 12'd1);
                            init_ml_rem_r     <= init_ml_cfg_r;
                            init_ml_done_r    <= (init_ml_cfg_r <= 8'd1);
                            init_ml_idx_r     <= 8'd0;
                            state             <= first_block_i ? ST_INIT_ZERO : (is_mq_i ? ST_MACRO_SETUP : ST_TILE_SETUP);
                        end
                    end
                end

                ST_INIT_ZERO: begin
                    m_valid <= 128'd0;
                    if (init_rem_active_r) begin
                        init_rem_r        <= init_rem_r - 12'd1;
                        init_acc_idx_r    <= init_acc_idx_r + 11'd1;
                        init_rem_active_r <= (init_rem_r > 12'd1);
                        init_rem_done_r   <= (init_rem_r <= 12'd2);
                    end
                    if (init_ml_rem_r != 8'd0) begin
                        init_ml_rem_r  <= init_ml_rem_r - 8'd1;
                        init_ml_idx_r  <= init_ml_idx_r + 8'd1;
                        init_ml_done_r <= (init_ml_rem_r <= 8'd2);
                    end
                    if (init_rem_done_r && init_ml_done_r) begin
                        state <= is_mq_i ? ST_MACRO_SETUP : ST_TILE_SETUP;
                    end
                end

                ST_MACRO_SETUP: begin
                    macro_len          <= next_mlen;
                    macro_end          <= macro_start + {6'd0, next_mlen};
                    macro_more_r       <= (macro_rem_w > 13'd64);
                    tile_start         <= macro_start;
                    tile_k_addr        <= macro_k_addr;
                    tile_v_addr        <= macro_v_addr;
                    mq_pass_r          <= 1'b0;
                    macro_single_sub_r <= 1'b0;
                    q_tm_valid_vec     <= 8'd0;
                    state              <= ST_TILE_SETUP;
                end

                ST_TILE_SETUP: begin
                    rem_len_r      <= rem_len;
                    pg_rem_r       <= cur_pg_rem;
                    pg_idx_r       <= cur_pg_idx;
                    pg_off_beats_r <= cur_pg_off * kv_row_beats_i;
                    state          <= ST_TILE_SETUP_CAP;
                end

                ST_TILE_SETUP_CAP: begin
                    cur_tlen <= next_tlen;
                    state    <= ST_TILE_SETUP2;
                end

                ST_TILE_SETUP2: begin
                    tile_more_r         <= (tile_start + {6'd0, cur_tlen} < (is_mq_i ? macro_end : block_len_i));
                    cur_tlen_m1_r       <= cur_tlen - 7'd1;
                    words_per_head_m1_r <= words_per_head - 6'd1;
                    cur_tile_beats      <= cur_tlen * kv_row_beats_i;
                    p_total             <= cur_tlen * num_heads_i;
                    if (is_mq_i) begin
                        if (!mq_pass_r && (tile_start == macro_start) && (tile_start + {6'd0, cur_tlen} == macro_end)) begin
                            macro_single_sub_r <= 1'b1;
                        end
                        if (paged_mode_i) begin
                            tile_k_addr <= k_ptab_rd + {16'd0, pg_off_beats_r, 4'd0};
                            tile_v_addr <= v_ptab_rd + {16'd0, pg_off_beats_r, 4'd0};
                        end
                        kv_phase_r <= mq_pass_r ? 2'd1 : 2'd0;
                    end else begin
                        kv_phase_r <= 2'd0;
                    end
                    cur_t        <= 7'd0;
                    cur_t_last_r <= (cur_tlen <= 7'd1);
                    cur_kv_beat  <= 7'd0;
                    cur_kh       <= 5'd0;
                    cur_c        <= 5'd0;
                    kh_base_h    <= 5'd0;
                    kh_q_base    <= 7'd0;
                    cur_q_base   <= 7'd0;
                    cur_q        <= 3'd0;
                    cur_q_last_r <= (nq_m1_eff_r == 3'd0);
                    q_chunk_base <= 10'd0;
                    q_acc_base   <= 11'd0;
                    q_tm_valid_r <= 1'b0;
                    kv_wr_idx    <= 10'd0;
                    kv_row_base  <= 10'd0;
                    kv_rd_pend_r <= 1'b0;
                    kv_rd_cap_r  <= 1'b0;
                    state        <= is_mq_i ? ST_KV_ISSUE : ST_K_ISSUE;
                end

                // -------------------- MQ Shared K/V Tile DMA Load --------------------
                ST_KV_ISSUE: begin
                    if (!rd_cmd_valid_o) begin
                        if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= (kv_phase_r == 2'd2) ? tile_v_addr : tile_k_addr;
                            rd_cmd_row_beats_o <= cur_tile_beats;
                        end
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        kv_wr_idx      <= 10'd0;
                        kv_wr_rem_r    <= cur_tile_beats[10:0];
                        state          <= ST_KV_LOAD;
                    end
                end

                ST_KV_LOAD: begin
                    if (rd_out_valid_i) begin
                        kv_wr_idx   <= kv_wr_idx + 10'd1;
                        kv_wr_rem_r <= kv_wr_rem_r - 11'd1;
                        if (kv_wr_rem_r <= 11'd1) begin
                            rd_busy_r <= 1'b1;
                            state     <= ST_KV_DMA_WAIT;
                        end
                    end
                end

                ST_KV_DMA_WAIT: begin
                    if (!rd_busy_r) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else begin
                            cur_q        <= 3'd0;
                            cur_q_last_r <= (nq_m1_eff_r == 3'd0);
                            q_chunk_base <= 10'd0;
                            q_acc_base   <= 11'd0;
                            cur_t        <= 7'd0;
                            cur_t_last_r <= (cur_tlen <= 7'd1);
                            cur_kv_beat  <= 7'd0;
                            kv_row_base  <= 10'd0;
                            kv_rd_pend_r <= 1'b0;
                            kv_rd_cap_r  <= 1'b0;
                            cur_kh       <= 5'd0;
                            cur_c        <= 5'd0;
                            kh_base_h    <= 5'd0;
                            kh_q_base    <= 7'd0;
                            cur_q_base   <= 7'd0;
                            if (kv_phase_r != 2'd2) begin
                                state <= ST_MQ_Q_SETUP;
                            end else begin
                                aux_h    <= 5'd0;
                                aux_pend <= 1'b0;
                                aux_h_d1 <= 5'd0;
                                state    <= ST_V_LOAD_P;
                            end
                        end
                    end
                end

                ST_MQ_Q_SETUP: begin
                    q_tile_mask  <= q_tile_mask_c;
                    q_tm_valid_r <= 1'b0;
                    cur_t        <= 7'd0;
                    cur_t_last_r <= (cur_tlen <= 7'd1);
                    cur_kv_beat  <= 7'd0;
                    kv_row_base  <= 10'd0;
                    kv_rd_pend_r <= 1'b0;
                    kv_rd_cap_r  <= 1'b0;
                    cur_kh       <= 5'd0;
                    cur_c        <= 5'd0;
                    kh_base_h    <= 5'd0;
                    kh_q_base    <= 7'd0;
                    cur_q_base   <= 7'd0;
                    state        <= ST_K_WAIT;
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
                    if (!is_mq_i) begin
                        if (rd_out_valid_i) begin
                            kv_beat_r     <= rd_out_data_i;
                            half_r        <= 1'b0;
                            m_r           <= 5'd0;
                            cur_q_base    <= kh_q_base;
                            row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                            state         <= ST_K_PROC;
                        end
                    end else begin
                        if (!kv_rd_pend_r && !kv_rd_cap_r) begin
                            kv_rd_pend_r <= 1'b1;
                        end else if (kv_rd_pend_r) begin
                            kv_rd_pend_r <= 1'b0;
                            kv_rd_cap_r  <= 1'b1;
                        end else begin
                            kv_rd_cap_r   <= 1'b0;
                            kv_beat_r     <= {kv_b3_q, kv_b2_q, kv_b1_q, kv_b0_q};
                            half_r        <= 1'b0;
                            m_r           <= 5'd0;
                            cur_q_base    <= kh_q_base;
                            row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                            state         <= ST_K_PROC;
                        end
                    end
                end

                ST_K_PROC: begin
                    k_v_s0     <= 1'b1;
                    k_h_s0     <= cur_h;
                    k_first_s0 <= (cur_c == 5'd0);
                    k_qodd_s0  <= q_rd_idx[0];
                    k_val_s0   <= k_rd_val;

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
                                drain_cnt   <= 3'd6;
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
                            ks_sa_r  <= sa_aux_rd;
                            ks_tm_r  <= (is_mq_i && !mq_pass_r) ? tm_aux_rd : tile_max[aux_h[3:0]];
                            ks_phase <= 2'd1;
                        end else if (ks_phase == 2'd1) begin
                            if (!is_mq_i || (!mq_pass_r && q_tile_mask[cur_t[3:0]])) begin
                                ks_tm_we_r[aux_h[3:0]] <= (is_mq_i ? !q_tm_valid_vec[cur_q] : !q_tm_valid_r) ||
                                                          ($signed(ks_sa_r) > $signed(ks_tm_r));
                            end
                            ks_phase <= 2'd2;
                        end else begin
                            aux_h    <= aux_h + 5'd1;
                            ks_phase <= 2'd0;
                        end
                    end else begin
                        ks_phase <= 2'd0;
                        if (!is_mq_i) begin
                            q_tm_valid_r <= 1'b1;
                        end else if (!mq_pass_r && q_tile_mask[cur_t[3:0]]) begin
                            q_tm_valid_vec[cur_q] <= 1'b1;
                        end
                        if (cur_t_last_r) begin
                            if (is_mq_i) begin
                                if (!mq_pass_r) begin
                                    // Pass 0 (macro-max K): advance q, then next sub-tile, then B1!
                                    if (cur_q_last_r) begin
                                        if (tile_more_r) begin
                                            tile_start  <= tile_start + {6'd0, cur_tlen};
                                            tile_k_addr <= tile_k_addr + {17'd0, cur_tile_beats[10:0], 4'd0};
                                            tile_v_addr <= tile_v_addr + {17'd0, cur_tile_beats[10:0], 4'd0};
                                            state       <= ST_TILE_SETUP;
                                        end else begin
                                            // Macro-max complete for all Q -> run B1 once per 64-row macro-tile!
                                            cur_q         <= 3'd0;
                                            cur_q_last_r  <= (nq_m1_eff_r == 3'd0);
                                            q_acc_base    <= 11'd0;
                                            head_acc_base <= 11'd0;
                                            aux_h         <= 5'd0;
                                            state         <= ST_B1_HEAD;
                                        end
                                    end else begin
                                        cur_q        <= cur_q + 3'd1;
                                        cur_q_last_r <= (cur_q + 3'd1 >= nq_m1_eff_r);
                                        q_chunk_base <= q_chunk_base + {2'd0, dim_beats_i, 1'b0};
                                        q_acc_base   <= q_acc_base + {2'd0, dim_words_i};
                                        state        <= ST_MQ_Q_SETUP;
                                    end
                                end else begin
                                    // Pass 1 (P+V): score_tile ready for cur_q -> run B2!
                                    p_t        <= 7'd0;
                                    p_h        <= 5'd0;
                                    p_iss_done <= 1'b0;
                                    p_done_cnt <= 11'd0;
                                    state      <= ST_B2_PCOMP;
                                end
                            end else begin
                                rd_busy_r <= 1'b1;
                                state     <= ST_K_DMA_WAIT;
                            end
                        end else begin
                            cur_t        <= cur_t + 7'd1;
                            cur_t_last_r <= (cur_t + 7'd1 >= cur_tlen_m1_r);
                            kv_row_base  <= kv_row_base + {3'd0, kv_row_beats_i};
                            state        <= ST_K_WAIT;
                        end
                    end
                end

                ST_K_DMA_WAIT: begin
                    if (!rd_busy_r) begin
                        if (rd_err_i) begin
                            exp_cache_valid <= 1'b0;
                            err_o           <= 1'b1;
                            done_o          <= 1'b1;
                            state           <= ST_IDLE;
                        end else begin
                            aux_h         <= 5'd0;
                            head_acc_base <= q_acc_base;
                            state         <= ST_B1_HEAD;
                        end
                    end
                end

                // -------------------- STEP B1: Online Max & 4-Lane Rescale --------------------
                ST_B1_HEAD: begin
                    if (is_mq_i && !q_tm_valid_vec[cur_q]) begin
                        // No unmasked keys for cur_q in this macro-tile -> skip B1
                        if (cur_q_last_r) begin
                            mq_pass_r  <= 1'b1;
                            tile_start <= macro_start;
                            if (!paged_mode_i) begin
                                tile_k_addr <= macro_k_addr;
                                tile_v_addr <= macro_v_addr;
                            end
                            if (macro_single_sub_r) begin
                                cur_q        <= 3'd0;
                                cur_q_last_r <= (nq_m1_eff_r == 3'd0);
                                q_chunk_base <= 10'd0;
                                q_acc_base   <= 11'd0;
                                kv_phase_r   <= 2'd1;
                                state        <= ST_MQ_Q_SETUP;
                            end else begin
                                state <= ST_TILE_SETUP;
                            end
                        end else begin
                            cur_q         <= cur_q + 3'd1;
                            cur_q_last_r  <= (cur_q + 3'd1 >= nq_m1_eff_r);
                            q_acc_base    <= q_acc_base + {2'd0, dim_words_i};
                            head_acc_base <= q_acc_base + {2'd0, dim_words_i};
                            aux_h         <= 5'd0;
                        end
                    end else if (aux_h >= num_heads_i) begin
                        if (is_mq_i) begin
                            if (cur_q_last_r) begin
                                mq_pass_r  <= 1'b1;
                                tile_start <= macro_start;
                                if (!paged_mode_i) begin
                                    tile_k_addr <= macro_k_addr;
                                    tile_v_addr <= macro_v_addr;
                                end
                                if (macro_single_sub_r) begin
                                    cur_q        <= 3'd0;
                                    cur_q_last_r <= (nq_m1_eff_r == 3'd0);
                                    q_chunk_base <= 10'd0;
                                    q_acc_base   <= 11'd0;
                                    kv_phase_r   <= 2'd1;
                                    state        <= ST_MQ_Q_SETUP;
                                end else begin
                                    state <= ST_TILE_SETUP;
                                end
                            end else begin
                                cur_q         <= cur_q + 3'd1;
                                cur_q_last_r  <= (cur_q + 3'd1 >= nq_m1_eff_r);
                                q_acc_base    <= q_acc_base + {2'd0, dim_words_i};
                                head_acc_base <= q_acc_base + {2'd0, dim_words_i};
                                aux_h         <= 5'd0;
                            end
                        end else begin
                            p_t        <= 7'd0;
                            p_h        <= 5'd0;
                            p_iss_done <= 1'b0;
                            p_done_cnt <= 11'd0;
                            state      <= ST_B2_PCOMP;
                        end
                    end else begin
                        b1_mvalid_r <= m_valid[ml_aux_idx];
                        b1_tmax_r   <= is_mq_i ? tm_aux_rd : tile_max[aux_h[3:0]];
                        b1_mreg_r   <= m_aux_rd;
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
                        m_valid[ml_aux_idx] <= 1'b1;
                        aux_h               <= aux_h + 5'd1;
                        head_acc_base       <= head_acc_base + {5'd0, words_per_head};
                        state               <= ST_B1_HEAD;
                    end else if (b1_gt_r) begin
                        rq_in_valid <= 1'b1;
                        rq_in_x     <= b1_diff_r;
                        rq_in_m     <= score_rq_m_i;
                        rq_in_s     <= {26'd0, score_rq_s_i};
                        rq_in_meta  <= 13'd0;
                        state       <= ST_B1_ALPHA_RQ;
                    end else begin
                        aux_h         <= aux_h + 5'd1;
                        head_acc_base <= head_acc_base + {5'd0, words_per_head};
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
                    alpha_r     <= p_exp_in_range ? exp_rd_q : 16'd0;
                    mac_step    <= 4'd0;
                    mac_acc64_0 <= 64'sd0;
                    state       <= ST_B1_RESCALE_L;
                end

                ST_B1_RESCALE_L: begin
                    // 2 partial products for unsigned 32b l_reg[q,h] * unsigned 16b alpha_r (lane 0)
                    case (mac_step)
                        4'd0: begin
                            mac_a0        <= {9'd0, l_lo_aux};
                            mac_b0        <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a0        <= {9'd0, l_hi_aux};
                            mac_b0        <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_acc64_0 <= mac_fsum_0;
                            mac_step    <= 4'd3;
                        end
                        4'd3: begin
                            mac_fsum_r0 <= mac_fsum_0;
                            mac_step    <= 4'd4;
                        end
                        4'd4: begin
                            resc_rnd_r <= resc_rnd_0;
                            mac_step   <= 4'd5;
                        end
                        4'd5: begin
                            resc_w <= 6'd0;
                            state  <= ST_B1_RESC_RD;
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_B1_RESC_RD: begin
                    mac_step    <= 4'd0;
                    mac_acc64_0 <= 64'sd0;
                    mac_acc64_1 <= 64'sd0;
                    mac_acc64_2 <= 64'sd0;
                    mac_acc64_3 <= 64'sd0;
                    state       <= ST_B1_RESC_CAP;
                end

                ST_B1_RESC_CAP: begin
                    cap_a0 <= acc_rd0_q;
                    cap_a1 <= acc_rd1_q;
                    cap_a2 <= acc_rd2_q;
                    cap_a3 <= acc_rd3_q;
                    state  <= ST_B1_RESC_MAC;
                end

                ST_B1_RESC_MAC: begin
                    // H5a: 4-lane parallel rescale (5 cycles/word instead of 20!)
                    case (mac_step)
                        4'd0: begin
                            mac_a0 <= {9'd0, cap_a0[15:0]}; mac_b0 <= {2'b00, alpha_r};
                            mac_a1 <= {9'd0, cap_a1[15:0]}; mac_b1 <= {2'b00, alpha_r};
                            mac_a2 <= {9'd0, cap_a2[15:0]}; mac_b2 <= {2'b00, alpha_r};
                            mac_a3 <= {9'd0, cap_a3[15:0]}; mac_b3 <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd0;
                            mac_acc64_0   <= 64'sd0;
                            mac_acc64_1   <= 64'sd0;
                            mac_acc64_2   <= 64'sd0;
                            mac_acc64_3   <= 64'sd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a0 <= {cap_a0[39], cap_a0[39:16]}; mac_b0 <= {2'b00, alpha_r};
                            mac_a1 <= {cap_a1[39], cap_a1[39:16]}; mac_b1 <= {2'b00, alpha_r};
                            mac_a2 <= {cap_a2[39], cap_a2[39:16]}; mac_b2 <= {2'b00, alpha_r};
                            mac_a3 <= {cap_a3[39], cap_a3[39:16]}; mac_b3 <= {2'b00, alpha_r};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_acc64_0 <= mac_fsum_0;
                            mac_acc64_1 <= mac_fsum_1;
                            mac_acc64_2 <= mac_fsum_2;
                            mac_acc64_3 <= mac_fsum_3;
                            mac_step    <= 4'd3;
                        end
                        4'd3: begin
                            mac_fsum_r0 <= mac_fsum_0;
                            mac_fsum_r1 <= mac_fsum_1;
                            mac_fsum_r2 <= mac_fsum_2;
                            mac_fsum_r3 <= mac_fsum_3;
                            mac_step    <= 4'd4;
                        end
                        4'd4: begin
                            resc_new0 <= resc_rnd_0[54:15];
                            resc_new1 <= resc_rnd_1[54:15];
                            resc_new2 <= resc_rnd_2[54:15];
                            resc_new3 <= resc_rnd_3[54:15];
                            mac_step  <= 4'd0;
                            state     <= ST_B1_RESC_WR;
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_B1_RESC_WR: begin
                    if (resc_w >= words_per_head_m1_r) begin
                        aux_h         <= aux_h + 5'd1;
                        head_acc_base <= head_acc_base + {5'd0, words_per_head};
                        state         <= ST_B1_HEAD;
                    end else begin
                        resc_w <= resc_w + 6'd1;
                        state  <= ST_B1_RESC_RD;
                    end
                end

                // -------------------- STEP B2: P-Compute --------------------
                ST_B2_PCOMP: begin
                    if (!p_iss_done) begin
                        p_st_v      <= 1'b1;
                        p_st_masked <= is_mq_i && !q_tile_mask[p_t[3:0]];
                        p_st_th     <= p_iss_pt_addr;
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
                        p_st_v2      <= 1'b1;
                        p_st_masked2 <= p_st_masked;
                        p_st_th2     <= p_st_th;
                        p_st_data2   <= st_rd_q;
                        p_m_r2       <= m_p_rd;
                    end

                    if (p_st_v2) begin
                        rq_in_valid <= 1'b1;
                        rq_in_x     <= diff_p;
                        rq_in_m     <= score_rq_m_i;
                        rq_in_s     <= {26'd0, score_rq_s_i};
                        rq_in_meta  <= {1'b0, p_st_masked2, p_st_th2};
                    end

                    if (p_done_cnt >= p_total) begin
                        if (is_mq_i) begin
                            if (cur_q_last_r) begin
                                kv_phase_r <= 2'd2;
                                state      <= ST_KV_ISSUE;
                            end else begin
                                cur_q        <= cur_q + 3'd1;
                                cur_q_last_r <= (cur_q + 3'd1 >= nq_m1_eff_r);
                                q_chunk_base <= q_chunk_base + {2'd0, dim_beats_i, 1'b0};
                                q_acc_base   <= q_acc_base + {2'd0, dim_words_i};
                                state        <= ST_MQ_Q_SETUP;
                            end
                        end else begin
                            cur_t        <= 7'd0;
                            cur_t_last_r <= (cur_tlen <= 7'd1);
                            cur_kv_beat  <= 7'd0;
                            cur_kh       <= 5'd0;
                            cur_c       <= 5'd0;
                            kh_base_h   <= 5'd0;
                            kh_q_base   <= 7'd0;
                            cur_q_base  <= 7'd0;
                            state       <= ST_V_ISSUE;
                        end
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
                            kv_rd_pend_r <= 1'b0;
                            kv_rd_cap_r  <= 1'b0;
                            state        <= ST_V_WAIT;
                        end
                    end
                end

                ST_V_WAIT: begin
                    if (!is_mq_i) begin
                        if (rd_out_valid_i) begin
                            kv_beat_r     <= rd_out_data_i;
                            sub_r         <= 2'd0;
                            m_r           <= 5'd0;
                            cur_q_base    <= kh_q_base;
                            proc_addr_v   <= q_acc_base + {3'd0, kh_q_base + {2'd0, cur_c}, 1'b0};
                            row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                            state         <= ST_V_PROC;
                        end
                    end else begin
                        if (!kv_rd_pend_r && !kv_rd_cap_r) begin
                            kv_rd_pend_r <= 1'b1;
                        end else if (kv_rd_pend_r) begin
                            kv_rd_pend_r <= 1'b0;
                            kv_rd_cap_r  <= 1'b1;
                        end else begin
                            kv_rd_cap_r   <= 1'b0;
                            kv_beat_r     <= {kv_b3_q, kv_b2_q, kv_b1_q, kv_b0_q};
                            sub_r         <= 2'd0;
                            m_r           <= 5'd0;
                            cur_q_base    <= kh_q_base;
                            proc_addr_v   <= q_acc_base + {3'd0, kh_q_base + {2'd0, cur_c}, 1'b0};
                            row_last_beat <= (cur_kv_beat + 7'd1 >= kv_row_beats_i);
                            state         <= ST_V_PROC;
                        end
                    end
                end

                ST_V_PROC: begin
                    v_s1       <= 1'b1;
                    v_waddr_s1 <= proc_addr_v;
                    v_prob_s1  <= $signed({1'b0, p_cur[cur_h]});
                    v_v4_s1    <= cur_v4;

                    if (m_r + 5'd1 < kv_mul_i) begin
                        m_r         <= m_r + 5'd1;
                        cur_q_base  <= cur_q_base + {2'd0, chunks_per_head_i};
                        proc_addr_v <= proc_addr_v + {5'd0, chunks_per_head_i, 1'b0};
                    end else begin
                        m_r        <= 5'd0;
                        cur_q_base <= kh_q_base;

                        if (sub_r == 2'd0) begin
                            proc_addr_v <= q_acc_base + {3'd0, kh_q_base + {2'd0, cur_c}, 1'b1};
                        end else if (sub_r == 2'd2) begin
                            proc_addr_v <= q_acc_base + {3'd0, kh_q_base + {2'd0, cur_c}, 1'b1};
                        end else begin
                            if (cur_c + 5'd1 >= chunks_per_head_i) begin
                                cur_c <= 5'd0;
                                if (cur_kh + 5'd1 >= num_kv_heads_i) begin
                                    cur_kh      <= 5'd0;
                                    kh_base_h   <= 5'd0;
                                    kh_q_base   <= 7'd0;
                                    cur_q_base  <= 7'd0;
                                    proc_addr_v <= q_acc_base;
                                end else begin
                                    cur_kh      <= cur_kh + 5'd1;
                                    kh_base_h   <= kh_base_h + kv_mul_i;
                                    kh_q_base   <= kh_q_base + q_stride_chunks_i[6:0];
                                    cur_q_base  <= kh_q_base + q_stride_chunks_i[6:0];
                                    proc_addr_v <= q_acc_base + {3'd0, kh_q_base + q_stride_chunks_i[6:0], 1'b0};
                                end
                            end else begin
                                cur_c       <= cur_c + 5'd1;
                                proc_addr_v <= q_acc_base + {3'd0, kh_q_base + {2'd0, cur_c} + 7'd1, 1'b0};
                            end
                        end

                        if (sub_r == 2'd3) begin
                            sub_r <= 2'd0;
                            if (row_last_beat) begin
                                cur_kv_beat <= 7'd0;
                                drain_cnt   <= 3'd3;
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
                        if (cur_t_last_r) begin
                            if (is_mq_i) begin
                                if (cur_q_last_r) begin
                                    if (tile_more_r) begin
                                        tile_start  <= tile_start + {6'd0, cur_tlen};
                                        tile_k_addr <= tile_k_addr + {17'd0, cur_tile_beats[10:0], 4'd0};
                                        tile_v_addr <= tile_v_addr + {17'd0, cur_tile_beats[10:0], 4'd0};
                                        state       <= ST_TILE_SETUP;
                                    end else if (macro_more_r) begin
                                        macro_start  <= macro_end;
                                        macro_k_addr <= macro_k_addr + tile_kv_bytes;
                                        macro_v_addr <= macro_v_addr + tile_kv_bytes;
                                        state        <= ST_MACRO_SETUP;
                                    end else if (last_block_i) begin
                                        cur_q         <= 3'd0;
                                        cur_q_last_r  <= (nq_m1_eff_r == 3'd0);
                                        q_acc_base    <= 11'd0;
                                        aux_h         <= 5'd0;
                                        head_acc_base <= 11'd0;
                                        fin_wr_addr   <= out_act_i[ACT_AW+3:4];
                                        fin_byte_cnt  <= 4'd0;
                                        fin_out_cnt   <= 14'd0;
                                        state         <= ST_FIN_HEAD;
                                    end else begin
                                        err_o  <= 1'b0;
                                        done_o <= 1'b1;
                                        state  <= ST_IDLE;
                                    end
                                end else begin
                                    cur_q        <= cur_q + 3'd1;
                                    cur_q_last_r <= (cur_q + 3'd1 >= nq_m1_eff_r);
                                    q_acc_base   <= q_acc_base + {2'd0, dim_words_i};
                                    cur_t        <= 7'd0;
                                    cur_t_last_r <= (cur_tlen <= 7'd1);
                                    cur_kv_beat  <= 7'd0;
                                    kv_row_base <= 10'd0;
                                    cur_kh      <= 5'd0;
                                    cur_c       <= 5'd0;
                                    kh_base_h   <= 5'd0;
                                    kh_q_base   <= 7'd0;
                                    cur_q_base  <= 7'd0;
                                    aux_h       <= 5'd0;
                                    aux_pend    <= 1'b0;
                                    aux_h_d1    <= 5'd0;
                                    state       <= ST_V_LOAD_P;
                                end
                            end else begin
                                rd_busy_r <= 1'b1;
                                state     <= ST_V_DMA_WAIT;
                            end
                        end else begin
                            cur_t        <= cur_t + 7'd1;
                            cur_t_last_r <= (cur_t + 7'd1 >= cur_tlen_m1_r);
                            kv_row_base  <= kv_row_base + {3'd0, kv_row_beats_i};
                            aux_h        <= 5'd0;
                            aux_pend     <= 1'b0;
                            aux_h_d1     <= 5'd0;
                            state        <= ST_V_LOAD_P;
                        end
                    end else begin
                        drain_cnt <= drain_cnt - 3'd1;
                    end
                end

                ST_V_DMA_WAIT: begin
                    if (!rd_busy_r) begin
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
                            cur_q         <= 3'd0;
                            cur_q_last_r  <= (nq_m1_eff_r == 3'd0);
                            q_acc_base    <= 11'd0;
                            aux_h         <= 5'd0;
                            head_acc_base <= 11'd0;
                            fin_wr_addr   <= out_act_i[ACT_AW+3:4];
                            fin_byte_cnt  <= 4'd0;
                            fin_out_cnt   <= 14'd0;
                            state         <= ST_FIN_HEAD;
                        end else begin
                            err_o  <= 1'b0;
                            done_o <= 1'b1;
                            state  <= ST_IDLE;
                        end
                    end
                end

                // -------------------- STEP D: 4-Lane Parallel Finalize --------------------
                ST_FIN_HEAD: begin
                    if (aux_h >= num_heads_i) begin
                        if (is_mq_i && !cur_q_last_r) begin
                            cur_q         <= cur_q + 3'd1;
                            cur_q_last_r  <= (cur_q + 3'd1 >= nq_m1_eff_r);
                            q_acc_base    <= q_acc_base + {2'd0, dim_words_i};
                            head_acc_base <= q_acc_base + {2'd0, dim_words_i};
                            aux_h         <= 5'd0;
                        end else begin
                            state <= ST_FIN_DRAIN;
                        end
                    end else begin
                        fin_l_r <= {l_hi_aux, l_lo_aux};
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
                    div_rem_sh_r <= div_rem_shift;
                    div_sub_r    <= div_rem_shift - {1'b0, div_den};
                    state        <= ST_FIN_DIV2;
                end

                ST_FIN_DIV2: begin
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
                    mac_step    <= 4'd0;
                    mac_acc64_0 <= 64'sd0;
                    mac_acc64_1 <= 64'sd0;
                    mac_acc64_2 <= 64'sd0;
                    mac_acc64_3 <= 64'sd0;
                    state       <= ST_FIN_CAP;
                end

                ST_FIN_CAP: begin
                    cap_a0 <= acc_rd0_q;
                    cap_a1 <= acc_rd1_q;
                    cap_a2 <= acc_rd2_q;
                    cap_a3 <= acc_rd3_q;
                    state  <= ST_FIN_MAC;
                end

                ST_FIN_MAC: begin
                    // H5a: 6 partial products for all 4 lanes concurrently, then emit 1 elem/cycle
                    case (mac_step)
                        4'd0: begin
                            mac_a0 <= {9'd0, cap_a0[15:0]}; mac_b0 <= {2'b00, inv_l_r[15:0]};
                            mac_a1 <= {9'd0, cap_a1[15:0]}; mac_b1 <= {2'b00, inv_l_r[15:0]};
                            mac_a2 <= {9'd0, cap_a2[15:0]}; mac_b2 <= {2'b00, inv_l_r[15:0]};
                            mac_a3 <= {9'd0, cap_a3[15:0]}; mac_b3 <= {2'b00, inv_l_r[15:0]};
                            mac_shift_sel <= 3'd0;
                            mac_acc64_0   <= 64'sd0;
                            mac_acc64_1   <= 64'sd0;
                            mac_acc64_2   <= 64'sd0;
                            mac_acc64_3   <= 64'sd0;
                            mac_step      <= 4'd1;
                        end
                        4'd1: begin
                            mac_a0 <= {9'd0, cap_a0[15:0]}; mac_b0 <= {2'b00, inv_l_r[31:16]};
                            mac_a1 <= {9'd0, cap_a1[15:0]}; mac_b1 <= {2'b00, inv_l_r[31:16]};
                            mac_a2 <= {9'd0, cap_a2[15:0]}; mac_b2 <= {2'b00, inv_l_r[31:16]};
                            mac_a3 <= {9'd0, cap_a3[15:0]}; mac_b3 <= {2'b00, inv_l_r[31:16]};
                            mac_shift_sel <= 3'd1;
                            mac_step      <= 4'd2;
                        end
                        4'd2: begin
                            mac_a0 <= {cap_a0[39], cap_a0[39:16]}; mac_b0 <= {2'b00, inv_l_r[15:0]};
                            mac_a1 <= {cap_a1[39], cap_a1[39:16]}; mac_b1 <= {2'b00, inv_l_r[15:0]};
                            mac_a2 <= {cap_a2[39], cap_a2[39:16]}; mac_b2 <= {2'b00, inv_l_r[15:0]};
                            mac_a3 <= {cap_a3[39], cap_a3[39:16]}; mac_b3 <= {2'b00, inv_l_r[15:0]};
                            mac_shift_sel <= 3'd1;
                            mac_acc64_0   <= mac_fsum_0;
                            mac_acc64_1   <= mac_fsum_1;
                            mac_acc64_2   <= mac_fsum_2;
                            mac_acc64_3   <= mac_fsum_3;
                            mac_step      <= 4'd3;
                        end
                        4'd3: begin
                            mac_a0 <= {9'd0, cap_a0[15:0]}; mac_b0 <= {2'b00, inv_l_r[47:32]};
                            mac_a1 <= {9'd0, cap_a1[15:0]}; mac_b1 <= {2'b00, inv_l_r[47:32]};
                            mac_a2 <= {9'd0, cap_a2[15:0]}; mac_b2 <= {2'b00, inv_l_r[47:32]};
                            mac_a3 <= {9'd0, cap_a3[15:0]}; mac_b3 <= {2'b00, inv_l_r[47:32]};
                            mac_shift_sel <= 3'd2;
                            mac_acc64_0   <= mac_fsum_0;
                            mac_acc64_1   <= mac_fsum_1;
                            mac_acc64_2   <= mac_fsum_2;
                            mac_acc64_3   <= mac_fsum_3;
                            mac_step      <= 4'd4;
                        end
                        4'd4: begin
                            mac_a0 <= {cap_a0[39], cap_a0[39:16]}; mac_b0 <= {2'b00, inv_l_r[31:16]};
                            mac_a1 <= {cap_a1[39], cap_a1[39:16]}; mac_b1 <= {2'b00, inv_l_r[31:16]};
                            mac_a2 <= {cap_a2[39], cap_a2[39:16]}; mac_b2 <= {2'b00, inv_l_r[31:16]};
                            mac_a3 <= {cap_a3[39], cap_a3[39:16]}; mac_b3 <= {2'b00, inv_l_r[31:16]};
                            mac_shift_sel <= 3'd2;
                            mac_acc64_0   <= mac_fsum_0;
                            mac_acc64_1   <= mac_fsum_1;
                            mac_acc64_2   <= mac_fsum_2;
                            mac_acc64_3   <= mac_fsum_3;
                            mac_step      <= 4'd5;
                        end
                        4'd5: begin
                            mac_a0 <= {cap_a0[39], cap_a0[39:16]}; mac_b0 <= {2'b00, inv_l_r[47:32]};
                            mac_a1 <= {cap_a1[39], cap_a1[39:16]}; mac_b1 <= {2'b00, inv_l_r[47:32]};
                            mac_a2 <= {cap_a2[39], cap_a2[39:16]}; mac_b2 <= {2'b00, inv_l_r[47:32]};
                            mac_a3 <= {cap_a3[39], cap_a3[39:16]}; mac_b3 <= {2'b00, inv_l_r[47:32]};
                            mac_shift_sel <= 3'd3;
                            mac_acc64_0   <= mac_fsum_0;
                            mac_acc64_1   <= mac_fsum_1;
                            mac_acc64_2   <= mac_fsum_2;
                            mac_acc64_3   <= mac_fsum_3;
                            mac_step      <= 4'd6;
                        end
                        4'd6: begin
                            mac_acc64_0 <= mac_fsum_0;
                            mac_acc64_1 <= mac_fsum_1;
                            mac_acc64_2 <= mac_fsum_2;
                            mac_acc64_3 <= mac_fsum_3;
                            mac_step    <= 4'd7;
                        end
                        4'd7: begin
                            mac_fsum_r0 <= mac_fsum_0;
                            mac_fsum_r1 <= mac_fsum_1;
                            mac_fsum_r2 <= mac_fsum_2;
                            mac_fsum_r3 <= mac_fsum_3;
                            mac_step    <= 4'd8;
                        end
                        4'd8: begin
                            fin_norm_r0 <= $signed(norm_rnd_0[63:32]);
                            fin_norm_r1 <= $signed(norm_rnd_1[63:32]);
                            fin_norm_r2 <= $signed(norm_rnd_2[63:32]);
                            fin_norm_r3 <= $signed(norm_rnd_3[63:32]);
                            mac_step    <= 4'd9;
                        end
                        4'd9: begin
                            rq_in_valid <= 1'b1;
                            rq_in_x     <= fin_norm_r0;
                            rq_in_m     <= attend_rq_m_i;
                            rq_in_s     <= {26'd0, attend_rq_s_i};
                            rq_in_meta  <= 13'h1000;
                            mac_step    <= 4'd10;
                        end
                        4'd10: begin
                            rq_in_valid <= 1'b1;
                            rq_in_x     <= fin_norm_r1;
                            rq_in_m     <= attend_rq_m_i;
                            rq_in_s     <= {26'd0, attend_rq_s_i};
                            rq_in_meta  <= 13'h1000;
                            mac_step    <= 4'd11;
                        end
                        4'd11: begin
                            rq_in_valid <= 1'b1;
                            rq_in_x     <= fin_norm_r2;
                            rq_in_m     <= attend_rq_m_i;
                            rq_in_s     <= {26'd0, attend_rq_s_i};
                            rq_in_meta  <= 13'h1000;
                            mac_step    <= 4'd12;
                        end
                        4'd12: begin
                            rq_in_valid <= 1'b1;
                            rq_in_x     <= fin_norm_r3;
                            rq_in_m     <= attend_rq_m_i;
                            rq_in_s     <= {26'd0, attend_rq_s_i};
                            rq_in_meta  <= 13'h1000;
                            mac_step    <= 4'd0;
                            if (fin_w >= words_per_head_m1_r) begin
                                aux_h         <= aux_h + 5'd1;
                                head_acc_base <= head_acc_base + {5'd0, words_per_head};
                                state         <= ST_FIN_HEAD;
                            end else begin
                                fin_w <= fin_w + 6'd1;
                                state <= ST_FIN_RD;
                            end
                        end
                        default: mac_step <= 4'd0;
                    endcase
                end

                ST_FIN_DRAIN: begin
                    if (fin_out_cnt >= fin_total_elems) begin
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
