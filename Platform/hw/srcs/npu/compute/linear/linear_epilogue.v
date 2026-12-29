`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Linear engine epilogue (NPU v6, NVEC=8, ACT_AW=12):
//   - Row result FIFO (hides requant latency behind weight streaming)
//   - Shared pipelined requant_pipe (bit-exact with FixedPoint.hpp)
//   - Fused output stages:
//       0: Out8     (sat8  -> act_sram byte write)
//       1: Out16    (sat16 -> act_sram halfword write)
//       2: Residual (sat16(old + v) -> act_sram RMW)
//       3: Out32    (int32 stream -> axi_wr_dma, 4 words/beat with tail WSTRB)
//       4: Argmax   (strict >, first row wins ties; writes 1 beat when nvec<=4,
//                    2 consecutive beats [0..3] & [4..7] when nvec>4)
//////////////////////////////////////////////////////////////////////////////////

module linear_epilogue #(
    parameter integer NVEC   = 8,
    parameter integer ACT_AW = 12,
    parameter integer VEC_W  = (NVEC > 1) ? $clog2(NVEC) : 1
) (
    input  wire                   clk,
    input  wire                   rst_n,

    // Job config
    input  wire                   cfg_start_pulse_i,
    input  wire [2:0]             cfg_epi_i,
    input  wire [VEC_W-1:0]       cfg_nvec_m1_i,
    input  wire [15:0]            cfg_rows_i,
    input  wire [15:0]            cfg_out_act_i,
    input  wire [15:0]            cfg_out_stride_i,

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

    localparam integer ROW_FIFO_W = 16 + 32 + 32 + NVEC*32; // 336 bits for NVEC=8
    localparam integer META_W     = 1 + 1 + VEC_W + 16;     // 21 bits for NVEC=8

    // ------------------------------------------------------------------------
    // Row result FIFO (DEPTH=16, backpressure at count >= 8)
    // ------------------------------------------------------------------------
    wire [ROW_FIFO_W-1:0] rf_wr_data = {row_idx_i, row_s_i, row_m_i, row_acc_i};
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
    wire [NVEC*32-1:0] rf_acc = rf_rd_data[NVEC*32-1:0];
    wire signed [31:0] rf_m   = $signed(rf_rd_data[NVEC*32 +: 32]);
    wire [31:0]        rf_s   = rf_rd_data[NVEC*32+32 +: 32];
    wire [15:0]        rf_idx = rf_rd_data[NVEC*32+64 +: 16];

    // ------------------------------------------------------------------------
    // Out32 beat packer FIFO (DEPTH=8, guarantees zero dropped beats)
    // ------------------------------------------------------------------------
    reg          pack_fifo_wr_en;
    reg  [143:0] pack_fifo_wr_data;
    wire [143:0] pack_fifo_rd_data;
    wire         pack_fifo_full;
    wire         pack_fifo_empty;
    wire [3:0]   pack_fifo_count;

    sync_fifo #(
        .WIDTH(144),
        .DEPTH(8)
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

    wire pack_afull = (pack_fifo_count >= 4'd4);

    // ------------------------------------------------------------------------
    // Issue elements (j = 0..nvec_m1) into requant_pipe
    // ------------------------------------------------------------------------
    reg [VEC_W-1:0]   iss_j;
    reg               iss_active;
    reg [NVEC*32-1:0] iss_acc_r;
    reg signed [31:0] iss_m_r;
    reg [31:0]        iss_s_r;
    reg [15:0]        iss_idx_r;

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

    // Track in-flight elements inside requant_pipe + Residual RMW
    reg [3:0]         rq_inflight;
    reg [1:0]         res_state;
    localparam [1:0] RES_IDLE = 2'd0;
    localparam [1:0] RES_RD   = 2'd1;
    localparam [1:0] RES_WR   = 2'd2;

    wire can_issue_res   = (cfg_epi_i != EPI_RES) || ((rq_inflight == 4'd0) && !rq_valid_i && (res_state == RES_IDLE));
    wire can_issue_out32 = (cfg_epi_i != EPI_OUT32) || !pack_afull;
    wire can_issue       = can_issue_res && can_issue_out32;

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

    // Output metadata decoded from requant_pipe output
    wire             out_last_row = rq_meta_o[META_W-1];
    wire             out_last_vec = rq_meta_o[META_W-2];
    wire [VEC_W-1:0] out_j        = rq_meta_o[16 +: VEC_W];
    wire [15:0]      out_row_idx  = rq_meta_o[15:0];

    // Address calculation for Out8 / Out16 / Residual (widened for NVEC=8 & 64 KiB)
    wire [19:0] out_base_off = {4'd0, cfg_out_act_i} + (out_j * cfg_out_stride_i);
    wire [19:0] addr_o8      = out_base_off + {4'd0, out_row_idx};
    wire [19:0] addr_o16     = out_base_off + {3'd0, out_row_idx, 1'b0};

    wire [7:0]  s8_val  = sat8_fn(rq_out_o);
    wire [15:0] s16_val = sat16_fn({rq_out_o[31], rq_out_o});

    // Residual RMW registers
    reg signed [31:0] res_v_r;
    reg [ACT_AW-1:0]  res_addr_r;
    reg [2:0]         res_half_idx_r;

    // Out32 packer registers
    reg [127:0] pack_data_r;
    reg [15:0]  pack_strb_r;
    reg [1:0]   pack_idx_r;

    // Argmax tracking registers (1 beat if nvec <= 4, 2 beats if nvec > 4)
    reg signed [31:0] best_v_r [0:NVEC-1];
    reg [31:0]        best_idx_r [0:NVEC-1];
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

    // Combinational next state for Out32 packer
    reg [127:0] next_pack_data;
    reg [15:0]  next_pack_strb;
    reg signed [15:0] res_old_h;
    reg signed [32:0] res_sum;

    integer a;
    always @(posedge clk) begin
        if (!rst_n) begin
            iss_j             <= {VEC_W{1'b0}};
            iss_active        <= 1'b0;
            iss_acc_r         <= {(NVEC*32){1'b0}};
            iss_m_r           <= 32'sd0;
            iss_s_r           <= 32'd0;
            iss_idx_r         <= 16'd0;
            rq_valid_i        <= 1'b0;
            rq_x_i            <= 32'sd0;
            rq_m_i            <= 32'sd0;
            rq_s_i            <= 32'd0;
            rq_meta_i         <= {META_W{1'b0}};
            rq_inflight       <= 4'd0;
            sram_wr_en_o      <= 1'b0;
            sram_wr_addr_o    <= {ACT_AW{1'b0}};
            sram_wr_data_o    <= 128'd0;
            sram_wr_strb_o    <= 16'd0;
            sram_rd_en_o      <= 1'b0;
            sram_rd_addr_o    <= {ACT_AW{1'b0}};
            res_state         <= RES_IDLE;
            res_v_r           <= 32'sd0;
            res_addr_r        <= {ACT_AW{1'b0}};
            res_half_idx_r    <= 3'd0;
            pack_data_r       <= 128'd0;
            pack_strb_r       <= 16'd0;
            pack_idx_r        <= 2'd0;
            pack_fifo_wr_en   <= 1'b0;
            pack_fifo_wr_data <= 144'd0;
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
                res_state       <= RES_IDLE;
                pack_data_r     <= 128'd0;
                pack_strb_r     <= 16'd0;
                pack_idx_r      <= 2'd0;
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
                        iss_acc_r  <= rf_acc;
                        iss_m_r    <= rf_m;
                        iss_s_r    <= rf_s;
                        iss_idx_r  <= rf_idx;
                        iss_j      <= {{(VEC_W-1){1'b0}}, 1'b1};

                        rq_valid_i <= 1'b1;
                        rq_x_i     <= $signed(rf_acc[31:0]);
                        rq_m_i     <= rf_m;
                        rq_s_i     <= rf_s;
                        rq_meta_i  <= {(rf_idx + 16'd1 >= cfg_rows_i),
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
                    rq_meta_i  <= {(iss_idx_r + 16'd1 >= cfg_rows_i),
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
                // Output side: handle requant_pipe result according to epi
                // ------------------------------------------------------------
                if (rq_valid_o) begin
                    case (cfg_epi_i)
                        EPI_OUT8: begin
                            sram_wr_en_o   <= 1'b1;
                            sram_wr_addr_o <= addr_o8[ACT_AW+3:4];
                            sram_wr_data_o <= {16{s8_val}};
                            sram_wr_strb_o <= 16'd1 << addr_o8[3:0];
                        end

                        EPI_OUT16: begin
                            sram_wr_en_o   <= 1'b1;
                            sram_wr_addr_o <= addr_o16[ACT_AW+3:4];
                            sram_wr_data_o <= {8{s16_val}};
                            sram_wr_strb_o <= 16'd3 << {addr_o16[3:1], 1'b0};
                        end

                        EPI_RES: begin
                            sram_rd_en_o   <= 1'b1;
                            sram_rd_addr_o <= addr_o16[ACT_AW+3:4];
                            res_v_r        <= rq_out_o;
                            res_addr_r     <= addr_o16[ACT_AW+3:4];
                            res_half_idx_r <= addr_o16[3:1];
                            res_state      <= RES_RD;
                        end

                        EPI_OUT32: begin
                            next_pack_data = pack_data_r;
                            next_pack_strb = pack_strb_r;
                            next_pack_data[32*pack_idx_r +: 32] = rq_out_o;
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
                            if (out_row_idx == 16'd0 || rq_out_o > best_v_r[out_j]) begin
                                best_v_r[out_j]   <= rq_out_o;
                                best_idx_r[out_j] <= {16'd0, out_row_idx};
                            end
                            if (out_last_row && out_last_vec) begin
                                argmax_wr_state <= AM_BEAT0;
                            end
                        end

                        default: begin
                        end
                    endcase
                end

                // Residual RMW completion (1-cycle SRAM read latency)
                if (res_state == RES_RD) begin
                    res_state <= RES_WR;
                end else if (res_state == RES_WR) begin
                    res_old_h      = $signed(sram_rd_data_i[16*res_half_idx_r +: 16]);
                    res_sum        = {{17{res_old_h[15]}}, res_old_h} + {res_v_r[31], res_v_r};
                    sram_wr_en_o   <= 1'b1;
                    sram_wr_addr_o <= res_addr_r;
                    sram_wr_data_o <= {8{sat16_fn(res_sum)}};
                    sram_wr_strb_o <= 16'd3 << {res_half_idx_r, 1'b0};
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
                    (res_state != RES_IDLE) || !pack_fifo_empty || pack_fifo_wr_en ||
                    (argmax_wr_state != AM_IDLE);

endmodule
