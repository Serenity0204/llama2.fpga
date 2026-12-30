`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Linear engine epilogue (NPU v8, NVEC=8, ACT_AW=13):
//   - Row result FIFO (hides requant latency behind weight streaming)
//   - Shared pipelined requant_pipe (bit-exact with FixedPoint.hpp)
//   - Fused output stages:
//       0: Out8     (sat8  -> act_sram byte write)
//       1: Out16    (sat16 -> act_sram halfword write)
//       2: Residual (sat16(old + v) -> act_sram RMW)
//       3: Out32    (int32 stream -> axi_wr_dma, 4 words/beat with tail WSTRB)
//       4: Argmax   (strict >, first row wins ties; writes 1 beat when nvec<=4,
//                    2 consecutive beats [0..3] & [4..7] when nvec>4)
//       5: Res32    (sat32(int48(old_i32) + shift_j(v)) -> act_sram 4B RMW;
//                    per-vec sign-magnitude shift in [-15..+15])
//////////////////////////////////////////////////////////////////////////////////

module linear_epilogue #(
    parameter integer NVEC   = 8,
    parameter integer ACT_AW = 13,
    parameter integer VEC_W  = (NVEC > 1) ? $clog2(NVEC) : 1
) (
    input  wire                   clk,
    input  wire                   rst_n,

    // Job config
    input  wire                   cfg_start_pulse_i,
    input  wire [2:0]             cfg_epi_i,
    input  wire [VEC_W-1:0]       cfg_nvec_m1_i,
    input  wire [15:0]            cfg_rows_i,
    input  wire [16:0]            cfg_out_act_i,
    input  wire [15:0]            cfg_out_stride_i,
    input  wire [39:0]            cfg_res32_shifts_i,

    // Completed row input from datapath
    input  wire                   row_valid_i,
    input  wire [NVEC*32-1:0]     row_acc_i,
    input  wire signed [31:0]     row_m_i,
    input  wire [31:0]            row_s_i,
    input  wire [15:0]            row_idx_i,

    output wire                   bp_o,
    output wire                   busy_o,
    output wire [31:0]            argmax_r0_o,

    // act_sram write port
    output reg                    sram_wr_en_o,
    output reg  [ACT_AW-1:0]      sram_wr_addr_o,
    output reg  [127:0]           sram_wr_data_o,
    output reg  [15:0]            sram_wr_strb_o,

    // act_sram read port (Residual only)
    output reg                    sram_rd_en_o,
    output reg  [ACT_AW-1:0]      sram_rd_addr_o,
    input  wire [127:0]           sram_rd_data_i,

    // Write DMA streaming input (Out32)
    output wire                   wr_in_valid_o,
    input  wire                   wr_in_ready_i,
    output wire [127:0]           wr_in_data_o,
    output wire [15:0]            wr_in_strb_o
);

    localparam [2:0] EPI_OUT8   = 3'd0;
    localparam [2:0] EPI_OUT16  = 3'd1;
    localparam [2:0] EPI_RES    = 3'd2;
    localparam [2:0] EPI_OUT32  = 3'd3;
    localparam [2:0] EPI_ARGMAX = 3'd4;
    localparam [2:0] EPI_RES32  = 3'd5;

    localparam integer ROW_FIFO_W = 1 + 16 + 32 + 32 + NVEC*32; // 337 bits for NVEC=8
    localparam integer META_W     = 1 + 1 + VEC_W + 16;         // 21 bits for NVEC=8

    // ------------------------------------------------------------------------
    // Row result FIFO (DEPTH=16, backpressure at count >= 8)
    // ------------------------------------------------------------------------
    wire                  row_is_last_in = (row_idx_i + 16'd1 >= cfg_rows_i);
    wire [ROW_FIFO_W-1:0] rf_wr_data     = {row_is_last_in, row_idx_i, row_s_i, row_m_i, row_acc_i};
    wire [ROW_FIFO_W-1:0] rf_rd_data;
    wire                  rf_full;
    wire                  rf_empty;
    wire [4:0]            rf_count;
    wire                  rf_rd_en;

    sync_fifo #(
        .WIDTH(ROW_FIFO_W),
        .DEPTH(16)
    ) u_row_fifo (
        .clk    (clk),
        .rst_n  (rst_n),
        .clear  (cfg_start_pulse_i),
        .wr_en  (row_valid_i),
        .wr_data(rf_wr_data),
        .full   (rf_full),
        .rd_en  (rf_rd_en),
        .rd_data(rf_rd_data),
        .empty  (rf_empty),
        .count  (rf_count)
    );

    wire _unused_rf_full = rf_full;
    assign bp_o = (rf_count >= 5'd8);

    // Unpack row FIFO head
    wire [NVEC*32-1:0] rf_acc      = rf_rd_data[NVEC*32-1:0];
    wire signed [31:0] rf_m        = $signed(rf_rd_data[NVEC*32 +: 32]);
    wire [31:0]        rf_s        = rf_rd_data[NVEC*32+32 +: 32];
    wire [15:0]        rf_idx      = rf_rd_data[NVEC*32+64 +: 16];
    wire               rf_last_row = rf_rd_data[NVEC*32+80];

    // ------------------------------------------------------------------------
    // Out32 beat packer FIFO (DEPTH=16, guarantees zero dropped beats with pipelined epilogue)
    // ------------------------------------------------------------------------
    reg          pack_fifo_wr_en;
    reg  [143:0] pack_fifo_wr_data;
    wire [143:0] pack_fifo_rd_data;
    wire         pack_fifo_full;
    wire         pack_fifo_empty;
    wire [4:0]   pack_fifo_count;

    sync_fifo #(
        .WIDTH(144),
        .DEPTH(16)
    ) u_pack_fifo (
        .clk    (clk),
        .rst_n  (rst_n),
        .clear  (cfg_start_pulse_i),
        .wr_en  (pack_fifo_wr_en),
        .wr_data(pack_fifo_wr_data),
        .full   (pack_fifo_full),
        .rd_en  (wr_in_valid_o && wr_in_ready_i),
        .rd_data(pack_fifo_rd_data),
        .empty  (pack_fifo_empty),
        .count  (pack_fifo_count)
    );

    wire _unused_pf_full = pack_fifo_full;
    assign wr_in_valid_o = !pack_fifo_empty;
    assign wr_in_data_o  = pack_fifo_rd_data[127:0];
    assign wr_in_strb_o  = pack_fifo_rd_data[143:128];

    wire pack_afull = (pack_fifo_count >= 5'd6);

    // ------------------------------------------------------------------------
    // Issue elements (j = 0..nvec_m1) into requant_pipe
    // ------------------------------------------------------------------------
    reg [VEC_W-1:0]   iss_j;
    reg               iss_active;
    reg [NVEC*32-1:0] iss_acc_r;
    reg signed [31:0] iss_m_r;
    reg [31:0]        iss_s_r;
    reg [15:0]        iss_idx_r;
    reg               iss_last_row_r;

    reg               rq_valid_i;
    reg signed [31:0] rq_x_i;
    reg signed [31:0] rq_m_i;
    reg [31:0]        rq_s_i;
    // Meta: {is_last_row, is_last_vec, j[VEC_W-1:0], row_idx[15:0]}
    reg [META_W-1:0]  rq_meta_i;

    wire              rq_valid_o;
    wire signed [31:0] rq_out_o;
    wire [META_W-1:0] rq_meta_o;

    requant_pipe #(
        .META_W(META_W)
    ) u_requant (
        .clk    (clk),
        .rst_n  (rst_n),
        .valid_i(rq_valid_i),
        .x_i    (rq_x_i),
        .m_i    (rq_m_i),
        .s_i    (rq_s_i),
        .meta_i (rq_meta_i),
        .valid_o(rq_valid_o),
        .out_o  (rq_out_o),
        .meta_o (rq_meta_o)
    );

    // Track in-flight elements inside requant_pipe + 2-stage address pipe + Residual RMW
    reg [3:0]         rq_inflight;
    reg               rq1_v, rq2_v;
    reg [2:0]         res_state;
    localparam [2:0] RES_IDLE = 3'd0;
    localparam [2:0] RES_RD   = 3'd1;
    localparam [2:0] RES_CAP  = 3'd2;
    localparam [2:0] RES_ADD  = 3'd3;
    localparam [2:0] RES_WR   = 3'd4;
    reg [1:0]         am_pipe_state;
    localparam [1:0] AMP_IDLE = 2'd0;
    localparam [1:0] AMP_CMP  = 2'd1;
    localparam [1:0] AMP_WR   = 2'd2;

    wire is_res_epi      = (cfg_epi_i == EPI_RES) || (cfg_epi_i == EPI_RES32);
    wire can_issue_res   = !is_res_epi || ((rq_inflight == 4'd0) && !rq_valid_i && !rq1_v && !rq2_v && (res_state == RES_IDLE));
    wire can_issue_am    = (cfg_epi_i != EPI_ARGMAX) || ((rq_inflight == 4'd0) && !rq_valid_i && !rq1_v && !rq2_v && (am_pipe_state == AMP_IDLE));
    wire can_issue_out32 = (cfg_epi_i != EPI_OUT32) || !pack_afull;
    wire can_issue       = can_issue_res && can_issue_am && can_issue_out32;

    // FWFT combinational pop from u_row_fifo so each row is consumed exactly once
    assign rf_rd_en = rst_n && !cfg_start_pulse_i && !iss_active && !rf_empty && can_issue;

    // ------------------------------------------------------------------------
    // Symmetric saturation helpers
    // ------------------------------------------------------------------------
    function [7:0] sat8_fn;
        input signed [31:0] x;
        begin
            if (x > 32'sd127)       sat8_fn = 8'd127;
            else if (x < -32'sd127) sat8_fn = -8'd127;
            else                    sat8_fn = x[7:0];
        end
    endfunction

    function [15:0] sat16_fn;
        input signed [32:0] x;
        begin
            if (x > 33'sd32767)       sat16_fn = 16'd32767;
            else if (x < -33'sd32767) sat16_fn = -16'd32767;
            else                      sat16_fn = x[15:0];
        end
    endfunction

    function [31:0] sat32_48_fn;
        input signed [47:0] x;
        begin
            if (x > 48'sd2147483647)       sat32_48_fn = 32'h7FFF_FFFF;
            else if (x < -48'sd2147483648) sat32_48_fn = 32'h8000_0000;
            else                           sat32_48_fn = x[31:0];
        end
    endfunction

    // Output metadata decoded from requant_pipe output (2-stage address pipe breaks mul -> add -> shift -> wr_addr)
    wire             rq0_last_row = rq_meta_o[META_W-1];
    wire             rq0_last_vec = rq_meta_o[META_W-2];
    wire [VEC_W-1:0] rq0_j        = rq_meta_o[16 +: VEC_W];
    wire [15:0]      rq0_row_idx  = rq_meta_o[15:0];
    wire [20:0]      rq0_base_off = {4'd0, cfg_out_act_i} + (rq0_j * cfg_out_stride_i);
    wire             _unused_rq0  = rq0_last_row ^ rq0_last_vec ^ (^rq0_row_idx);

    reg signed [31:0] rq1_out_r, rq2_out_r;
    reg [7:0]         rq2_s8_r;
    reg [15:0]        rq2_s16_r;
    (* max_fanout = 4 *) reg [META_W-1:0] rq1_meta_r, rq2_meta_r;
    reg               rq2_is_row0_r;
    reg [20:0]        rq1_base_off_r;
    reg [20:0]        rq2_addr_o8_r, rq2_addr_o16_r, rq2_addr_o32_r;

    wire             out_last_row = rq2_meta_r[META_W-1];
    wire             out_last_vec = rq2_meta_r[META_W-2];
    wire [VEC_W-1:0] out_j        = rq2_meta_r[16 +: VEC_W];
    wire [15:0]      out_row_idx  = rq2_meta_r[15:0];

    // Residual / Res32 RMW registers (pipelined pre-round -> shift -> 48b add -> sat/write)
    reg signed [31:0] res_v_r;
    reg [3:0]         res_shift_mag_r;
    reg               res_shift_dir_r;
    reg signed [47:0] res_v_pre_r;
    reg signed [47:0] res_v_sh_r;
    reg [ACT_AW-1:0]  res_addr_r;
    reg [2:0]         res_half_idx_r;
    reg [1:0]         res_word_idx_r;
    reg               res_is_i32_r;
    reg signed [15:0] res_old_h_r;
    reg signed [31:0] res_old_w_r;
    reg signed [32:0] res16_sum_r;
    reg signed [47:0] res32_sum_r;

    // Out32 packer registers
    reg [127:0] pack_data_r;
    reg [15:0]  pack_strb_r;
    reg [1:0]   pack_idx_r;

    // Argmax tracking registers (1 beat if nvec <= 4, 2 beats if nvec > 4)
    // 2-stage AM_CMP -> AM_WR breaks 8:1 mux -> 32b signed compare -> CE!
    reg signed [31:0] best_v_r [0:NVEC-1];
    reg [31:0]        best_idx_r [0:NVEC-1];
    reg signed [31:0] am_val_r, am_old_r;
    reg [VEC_W-1:0]   am_j_r;
    reg [15:0]        am_idx_r;
    reg               am_row0_r, am_last_r, am_gt_r;
    reg [1:0]         argmax_wr_state;
    localparam [1:0] AM_IDLE  = 2'd0;
    localparam [1:0] AM_BEAT0 = 2'd1;
    localparam [1:0] AM_BEAT1 = 2'd2;

    assign argmax_r0_o = best_idx_r[0];

    wire [255:0] best_idx_flat;
    genvar gi;
    generate
        for (gi = 0; gi < 8; gi = gi + 1) begin : gen_am_flat
            if (gi < NVEC) begin : gen_am_valid
                assign best_idx_flat[32*gi +: 32] = best_idx_r[gi];
            end else begin : gen_am_zero
                assign best_idx_flat[32*gi +: 32] = 32'd0;
            end
        end
    endgenerate

    wire [3:0]  nvec_m1_ext  = {{(4-VEC_W){1'b0}}, cfg_nvec_m1_i};
    wire        am_two_beats = (nvec_m1_ext >= 4'd4);
    wire [15:0] argmax_strb0 = (nvec_m1_ext == 4'd0) ? 16'h000F :
                               (nvec_m1_ext == 4'd1) ? 16'h00FF :
                               (nvec_m1_ext == 4'd2) ? 16'h0FFF : 16'hFFFF;
    wire [15:0] argmax_strb1 = (nvec_m1_ext == 4'd4) ? 16'h000F :
                               (nvec_m1_ext == 4'd5) ? 16'h00FF :
                               (nvec_m1_ext == 4'd6) ? 16'h0FFF : 16'hFFFF;

    // Combinational next state for Out32 packer & Residual sum
    reg [127:0] next_pack_data;
    reg [15:0]  next_pack_strb;
    wire signed [47:0] res_v_ext = {{16{res_v_r[31]}}, res_v_r};
    wire signed [47:0] res_rhalf = (res_shift_mag_r == 4'd0) ? 48'sd0 : (48'sd1 <<< (res_shift_mag_r - 4'd1));
    wire signed [32:0] res16_sum = {{17{res_old_h_r[15]}}, res_old_h_r} + {res_v_r[31], res_v_r};
    wire signed [47:0] res32_sum = {{16{res_old_w_r[31]}}, res_old_w_r} + res_v_sh_r;

    integer a;
    always @(posedge clk) begin
        if (!rst_n) begin
            iss_j             <= {VEC_W{1'b0}};
            iss_active        <= 1'b0;
            iss_acc_r         <= {(NVEC*32){1'b0}};
            iss_m_r           <= 32'sd0;
            iss_s_r           <= 32'd0;
            iss_idx_r         <= 16'd0;
            iss_last_row_r    <= 1'b0;
            rq_valid_i        <= 1'b0;
            rq_x_i            <= 32'sd0;
            rq_m_i            <= 32'sd0;
            rq_s_i            <= 32'd0;
            rq_meta_i         <= {META_W{1'b0}};
            rq_inflight       <= 4'd0;
            rq1_v             <= 1'b0;
            rq2_v             <= 1'b0;
            rq1_out_r         <= 32'sd0;
            rq2_out_r         <= 32'sd0;
            rq2_s8_r          <= 8'd0;
            rq2_s16_r         <= 16'd0;
            rq1_meta_r        <= {META_W{1'b0}};
            rq2_meta_r        <= {META_W{1'b0}};
            rq2_is_row0_r     <= 1'b0;
            rq1_base_off_r    <= 21'd0;
            rq2_addr_o8_r     <= 21'd0;
            rq2_addr_o16_r    <= 21'd0;
            rq2_addr_o32_r    <= 21'd0;
            sram_wr_en_o      <= 1'b0;
            sram_wr_addr_o    <= {ACT_AW{1'b0}};
            sram_wr_data_o    <= 128'd0;
            sram_wr_strb_o    <= 16'd0;
            sram_rd_en_o      <= 1'b0;
            sram_rd_addr_o    <= {ACT_AW{1'b0}};
            res_state         <= RES_IDLE;
            res_v_r           <= 32'sd0;
            res_shift_mag_r   <= 4'd0;
            res_shift_dir_r   <= 1'b0;
            res_v_pre_r       <= 48'sd0;
            res_v_sh_r        <= 48'sd0;
            res_addr_r        <= {ACT_AW{1'b0}};
            res_half_idx_r    <= 3'd0;
            res_word_idx_r    <= 2'd0;
            res_is_i32_r      <= 1'b0;
            res_old_h_r       <= 16'sd0;
            res_old_w_r       <= 32'sd0;
            res16_sum_r       <= 33'sd0;
            res32_sum_r       <= 48'sd0;
            pack_data_r       <= 128'd0;
            pack_strb_r       <= 16'd0;
            pack_idx_r        <= 2'd0;
            pack_fifo_wr_en   <= 1'b0;
            pack_fifo_wr_data <= 144'd0;
            am_pipe_state     <= AMP_IDLE;
            am_val_r          <= 32'sd0;
            am_old_r          <= 32'sd0;
            am_j_r            <= {VEC_W{1'b0}};
            am_idx_r          <= 16'd0;
            am_row0_r         <= 1'b0;
            am_last_r         <= 1'b0;
            am_gt_r           <= 1'b0;
            argmax_wr_state   <= AM_IDLE;
            for (a = 0; a < NVEC; a = a + 1) begin
                best_v_r[a]   <= 32'sd0;
                best_idx_r[a] <= 32'd0;
            end
        end else begin
            rq_valid_i      <= 1'b0;
            sram_wr_en_o    <= 1'b0;
            sram_rd_en_o    <= 1'b0;
            pack_fifo_wr_en <= 1'b0;

            if (cfg_start_pulse_i) begin
                iss_active      <= 1'b0;
                iss_j           <= {VEC_W{1'b0}};
                rq_inflight     <= 4'd0;
                rq1_v           <= 1'b0;
                rq2_v           <= 1'b0;
                res_state       <= RES_IDLE;
                pack_data_r     <= 128'd0;
                pack_strb_r     <= 16'd0;
                pack_idx_r      <= 2'd0;
                am_pipe_state   <= AMP_IDLE;
                argmax_wr_state <= AM_IDLE;
                for (a = 0; a < NVEC; a = a + 1) begin
                    best_v_r[a]   <= 32'sd0;
                    best_idx_r[a] <= 32'd0;
                end
            end else begin
                // Track elements entering/leaving requant_pipe
                case ({rq_valid_i, rq_valid_o})
                    2'b10:   rq_inflight <= rq_inflight + 4'd1;
                    2'b01:   rq_inflight <= rq_inflight - 4'd1;
                    default: rq_inflight <= rq_inflight;
                endcase

                // ------------------------------------------------------------
                // Issue side: pop row FIFO & push j=0..nvec_m1 into requant
                // ------------------------------------------------------------
                if (!iss_active) begin
                    if (!rf_empty && can_issue) begin
                        iss_acc_r      <= rf_acc;
                        iss_m_r        <= rf_m;
                        iss_s_r        <= rf_s;
                        iss_idx_r      <= rf_idx;
                        iss_last_row_r <= rf_last_row;
                        iss_j          <= {{(VEC_W-1){1'b0}}, 1'b1};

                        rq_valid_i <= 1'b1;
                        rq_x_i     <= $signed(rf_acc[31:0]);
                        rq_m_i     <= rf_m;
                        rq_s_i     <= rf_s;
                        rq_meta_i  <= {rf_last_row,
                                       (cfg_nvec_m1_i == {VEC_W{1'b0}}),
                                       {VEC_W{1'b0}},
                                       rf_idx};

                        iss_active <= (cfg_nvec_m1_i != {VEC_W{1'b0}});
                    end
                end else if (can_issue) begin
                    rq_valid_i <= 1'b1;
                    rq_x_i     <= $signed(iss_acc_r[32*iss_j +: 32]);
                    rq_m_i     <= iss_m_r;
                    rq_s_i     <= iss_s_r;
                    rq_meta_i  <= {iss_last_row_r,
                                   (iss_j == cfg_nvec_m1_i),
                                   iss_j,
                                   iss_idx_r};
                    if (iss_j == cfg_nvec_m1_i) begin
                        iss_active <= 1'b0;
                        iss_j      <= {VEC_W{1'b0}};
                    end else begin
                        iss_j <= iss_j + {{(VEC_W-1){1'b0}}, 1'b1};
                    end
                end

                // ------------------------------------------------------------
                // Output address pipeline (breaks requant meta -> mul -> add -> shift -> wr_addr)
                // ------------------------------------------------------------
                rq1_v <= rq_valid_o;
                if (rq_valid_o) begin
                    rq1_out_r      <= rq_out_o;
                    rq1_meta_r     <= rq_meta_o;
                    rq1_base_off_r <= rq0_base_off;
                end

                rq2_v <= rq1_v;
                if (rq1_v) begin
                    rq2_out_r      <= rq1_out_r;
                    rq2_s8_r       <= sat8_fn(rq1_out_r);
                    rq2_s16_r      <= sat16_fn({rq1_out_r[31], rq1_out_r});
                    rq2_meta_r     <= rq1_meta_r;
                    rq2_is_row0_r  <= (rq1_meta_r[15:0] == 16'd0);
                    rq2_addr_o8_r  <= rq1_base_off_r + {5'd0, rq1_meta_r[15:0]};
                    rq2_addr_o16_r <= rq1_base_off_r + {4'd0, rq1_meta_r[15:0], 1'b0};
                    rq2_addr_o32_r <= rq1_base_off_r + {3'd0, rq1_meta_r[15:0], 2'b00};
                end

                // ------------------------------------------------------------
                // Output side: handle pipelined requant result according to epi
                // ------------------------------------------------------------
                if (rq2_v) begin
                    case (cfg_epi_i)
                        EPI_OUT8: begin
                            sram_wr_en_o   <= 1'b1;
                            sram_wr_addr_o <= rq2_addr_o8_r[ACT_AW+3:4];
                            sram_wr_data_o <= {16{rq2_s8_r}};
                            sram_wr_strb_o <= 16'd1 << rq2_addr_o8_r[3:0];
                        end

                        EPI_OUT16: begin
                            sram_wr_en_o   <= 1'b1;
                            sram_wr_addr_o <= rq2_addr_o16_r[ACT_AW+3:4];
                            sram_wr_data_o <= {8{rq2_s16_r}};
                            sram_wr_strb_o <= 16'd3 << {rq2_addr_o16_r[3:1], 1'b0};
                        end

                        EPI_RES: begin
                            sram_rd_en_o   <= 1'b1;
                            sram_rd_addr_o <= rq2_addr_o16_r[ACT_AW+3:4];
                            res_v_r        <= rq2_out_r;
                            res_addr_r     <= rq2_addr_o16_r[ACT_AW+3:4];
                            res_half_idx_r <= rq2_addr_o16_r[3:1];
                            res_is_i32_r   <= 1'b0;
                            res_state      <= RES_RD;
                        end

                        EPI_RES32: begin
                            sram_rd_en_o    <= 1'b1;
                            sram_rd_addr_o  <= rq2_addr_o32_r[ACT_AW+3:4];
                            res_v_r         <= rq2_out_r;
                            res_shift_mag_r <= cfg_res32_shifts_i[4*out_j +: 4];
                            res_shift_dir_r <= cfg_res32_shifts_i[32 + out_j];
                            res_addr_r      <= rq2_addr_o32_r[ACT_AW+3:4];
                            res_word_idx_r  <= rq2_addr_o32_r[3:2];
                            res_is_i32_r    <= 1'b1;
                            res_state       <= RES_RD;
                        end

                        EPI_OUT32: begin
                            next_pack_data = pack_data_r;
                            next_pack_strb = pack_strb_r;
                            next_pack_data[32*pack_idx_r +: 32] = rq2_out_r;
                            next_pack_strb[4*pack_idx_r +: 4]   = 4'hF;

                            if (pack_idx_r == 2'd3 || (out_last_row && out_last_vec)) begin
                                pack_fifo_wr_en   <= 1'b1;
                                pack_fifo_wr_data <= {next_pack_strb, next_pack_data};
                                pack_data_r       <= 128'd0;
                                pack_strb_r       <= 16'd0;
                                pack_idx_r        <= 2'd0;
                            end else begin
                                pack_data_r <= next_pack_data;
                                pack_strb_r <= next_pack_strb;
                                pack_idx_r  <= pack_idx_r + 2'd1;
                            end
                        end

                        EPI_ARGMAX: begin
                            am_val_r      <= rq2_out_r;
                            am_old_r      <= best_v_r[out_j];
                            am_j_r        <= out_j;
                            am_idx_r      <= out_row_idx;
                            am_row0_r     <= rq2_is_row0_r;
                            am_last_r     <= out_last_row && out_last_vec;
                            am_pipe_state <= AMP_CMP;
                        end

                        default: begin
                        end
                    endcase
                end

                // Argmax 2-stage compare & commit (pure FF -> compare -> FF)
                if (am_pipe_state == AMP_CMP) begin
                    am_gt_r       <= am_row0_r || (am_val_r > am_old_r);
                    am_pipe_state <= AMP_WR;
                end else if (am_pipe_state == AMP_WR) begin
                    if (am_gt_r) begin
                        best_v_r[am_j_r]   <= am_val_r;
                        best_idx_r[am_j_r] <= {16'd0, am_idx_r};
                    end
                    if (am_last_r) begin
                        argmax_wr_state <= AM_BEAT0;
                    end
                    am_pipe_state <= AMP_IDLE;
                end

                // Residual / Res32 RMW completion (pre-round & shift overlap BRAM read latency)
                if (res_state == RES_RD) begin
                    res_v_pre_r <= (res_shift_dir_r && res_shift_mag_r != 4'd0) ? (res_v_ext + res_rhalf) : res_v_ext;
                    res_state   <= RES_CAP;
                end else if (res_state == RES_CAP) begin
                    res_old_h_r <= $signed(sram_rd_data_i[16*res_half_idx_r +: 16]);
                    res_old_w_r <= $signed(sram_rd_data_i[32*res_word_idx_r +: 32]);
                    res_v_sh_r  <= res_shift_dir_r ? (res_v_pre_r >>> res_shift_mag_r) : (res_v_pre_r <<< res_shift_mag_r);
                    res_state   <= RES_ADD;
                end else if (res_state == RES_ADD) begin
                    res16_sum_r <= res16_sum;
                    res32_sum_r <= res32_sum;
                    res_state   <= RES_WR;
                end else if (res_state == RES_WR) begin
                    sram_wr_en_o   <= 1'b1;
                    sram_wr_addr_o <= res_addr_r;
                    if (res_is_i32_r) begin
                        sram_wr_data_o <= {4{sat32_48_fn(res32_sum_r)}};
                        sram_wr_strb_o <= 16'h000F << {res_word_idx_r, 2'b00};
                    end else begin
                        sram_wr_data_o <= {8{sat16_fn(res16_sum_r)}};
                        sram_wr_strb_o <= 16'd3 << {res_half_idx_r, 1'b0};
                    end
                    res_state      <= RES_IDLE;
                end

                // Argmax final write(s) after last best_idx_r update has settled
                if (argmax_wr_state == AM_BEAT0) begin
                    sram_wr_en_o    <= 1'b1;
                    sram_wr_addr_o  <= cfg_out_act_i[ACT_AW+3:4];
                    sram_wr_data_o  <= best_idx_flat[127:0];
                    sram_wr_strb_o  <= argmax_strb0;
                    argmax_wr_state <= am_two_beats ? AM_BEAT1 : AM_IDLE;
                end else if (argmax_wr_state == AM_BEAT1) begin
                    sram_wr_en_o    <= 1'b1;
                    sram_wr_addr_o  <= cfg_out_act_i[ACT_AW+3:4] + {{(ACT_AW-1){1'b0}}, 1'b1};
                    sram_wr_data_o  <= best_idx_flat[255:128];
                    sram_wr_strb_o  <= argmax_strb1;
                    argmax_wr_state <= AM_IDLE;
                end
            end
        end
    end

    assign busy_o = !rf_empty || iss_active || rq_valid_i || (rq_inflight != 4'd0) ||
                    rq1_v || rq2_v || (res_state != RES_IDLE) || (am_pipe_state != AMP_IDLE) ||
                    !pack_fifo_empty || pack_fifo_wr_en || (argmax_wr_state != AM_IDLE);

endmodule
