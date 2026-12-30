`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Control FSM and address/beat/row sequencer for linear_unit (NPU v8).
//
// Parameterized for NVEC=8, ACT_AW=13 (128 KiB act_sram):
//   - Command validation (returns BadConfig on invalid shapes/alignment/bounds)
//   - 17-bit act_sram byte addresses: x_act={mode[12],arg2[15:0]}, out_act={mode[13],arg2[47:32]}
//   - EPI_RES32 per-vector shift: mag[j]=res32_shifts[4*j+:4], dir[j]=mode[14+j] (0=left, 1=right rnd)
//   - Argmax requires 16 B when nvec <= 4, 32 B (2 beats) when nvec > 4
//   - Preloading nvec activation vectors from act_sram into datapath x_buf
//   - Issuing contiguous AXI4 read DMA (and write DMA for Out32)
//   - Parsing QMatrix row records: [header beat, scale beats (int4), weight beats]
//   - Coordinating completion & error/argmax result reporting
//////////////////////////////////////////////////////////////////////////////////

module linear_ctrl #(
    parameter integer NVEC   = 8,
    parameter integer ACT_AW = 13,
    parameter integer VEC_W  = (NVEC > 1) ? $clog2(NVEC) : 1
) (
    input  wire              clk,
    input  wire              rst_n,

    // Dispatch interface
    input  wire              start_i,
    input  wire [5:0]        op_i,
    input  wire [31:0]       mode_i,
    input  wire [31:0]       res32_shifts_i,
    input  wire [63:0]       arg0_i,
    input  wire [63:0]       arg1_i,
    input  wire [63:0]       arg2_i,
    output reg               done_o,
    output reg  [31:0]       result_o,

    // Config outputs to datapath & epilogue
    output reg               cfg_is_int4_o,
    output reg  [2:0]        cfg_epi_o,
    output reg  [VEC_W-1:0]  cfg_nvec_m1_o,
    output reg  [15:0]       cfg_rows_o,
    output reg  [16:0]       cfg_out_act_o,
    output reg  [15:0]       cfg_out_stride_o,
    output reg  [39:0]       cfg_res32_shifts_o,
    output reg               cfg_start_pulse_o,

    // act_sram read port (used during ST_LOAD_X)
    output wire              x_sram_rd_en_o,
    output wire [ACT_AW-1:0] x_sram_rd_addr_o,
    input  wire [127:0]      x_sram_rd_data_i,

    // Datapath preload ports (x_buf & scale_buf)
    output reg               x_wr_en_o,
    (* max_fanout = 8 *) output reg  [VEC_W-1:0]  x_wr_vec_o,
    (* max_fanout = 8 *) output reg  [6:0]        x_wr_beat_o,
    output reg  [127:0]      x_wr_data_o,

    output reg               scale_wr_en_o,
    output reg  [1:0]        scale_wr_idx_o,
    output reg  [127:0]      scale_wr_data_o,

    // Datapath weight beat feed interface
    output wire              feed_valid_o,
    output wire [127:0]      feed_w_beat_o,
    output reg  [6:0]        feed_w_beat_idx_o,
    output reg  [15:0]       feed_row_idx_o,
    output reg  signed [31:0] feed_row_m_o,
    output reg  [31:0]       feed_row_s_o,
    output reg  [5:0]        feed_grp_idx_o,
    output reg               feed_grp_first_o,
    output reg               feed_grp_last_o,
    output reg               feed_row_first_o,
    output reg               feed_row_last_o,
    input  wire              dp_busy_i,

    // Epilogue status & backpressure
    input  wire              epi_bp_i,
    input  wire              epi_busy_i,
    input  wire [31:0]       epi_argmax_r0_i,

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

    // Write DMA command interface (Out32)
    output reg               wr_cmd_valid_o,
    input  wire              wr_cmd_ready_i,
    output reg  [31:0]       wr_cmd_addr_o,
    output reg  [23:0]       wr_cmd_total_beats_o,
    input  wire              wr_busy_i,
    input  wire              wr_err_i
);

    localparam [31:0] STATUS_OK  = 32'd0;
    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR = {2'd2, 30'd0};

    localparam [2:0] EPI_OUT8   = 3'd0;
    localparam [2:0] EPI_OUT16  = 3'd1;
    localparam [2:0] EPI_RES    = 3'd2;
    localparam [2:0] EPI_OUT32  = 3'd3;
    localparam [2:0] EPI_ARGMAX = 3'd4;
    localparam [2:0] EPI_RES32  = 3'd5;

    localparam integer ACT_BYTES = (1 << (ACT_AW + 4)); // 131072

    localparam [2:0] ST_IDLE      = 3'd0;
    localparam [2:0] ST_CHECK1    = 3'd1;
    localparam [2:0] ST_CHECK2    = 3'd2;
    localparam [2:0] ST_CHECK3    = 3'd3;
    localparam [2:0] ST_LOAD_X    = 3'd4;
    localparam [2:0] ST_ISSUE_DMA = 3'd5;
    localparam [2:0] ST_STREAM    = 3'd6;
    localparam [2:0] ST_DRAIN     = 3'd7;

    localparam [1:0] PH_HDR    = 2'd0;
    localparam [1:0] PH_SCALE  = 2'd1;
    localparam [1:0] PH_WEIGHT = 2'd2;

    // 1-cycle input register stage breaks u_regfile -> validation/DSP critical path
    reg [5:0]  op_r;
    reg [31:0] mode_r;
    reg [31:0] res32_shifts_r;
    reg [63:0] arg0_r;
    reg [63:0] arg1_r;
    reg [63:0] arg2_r;

    // Decode registered command fields (17-bit act_sram addresses via mode[13:12])
    wire [31:0] in_w_ddr      = arg0_r[31:0];
    wire [31:0] in_ddr_out    = arg0_r[63:32];
    wire [31:0] in_rows       = arg1_r[31:0];
    wire [31:0] in_cols       = arg1_r[63:32];
    wire [16:0] in_x_act      = {mode_r[12], arg2_r[15:0]};
    wire [15:0] in_x_stride   = arg2_r[31:16];
    wire [16:0] in_out_act    = {mode_r[13], arg2_r[47:32]};
    wire [15:0] in_out_stride = arg2_r[63:48];

    wire [2:0]  in_epi        = mode_r[2:0];
    wire        in_is_int4    = mode_r[3];
    wire [1:0]  in_gshift_c   = mode_r[5:4];
    wire        in_is_int6    = mode_r[6];
    wire [3:0]  in_nvec_m1    = mode_r[11:8];
    wire [3:0]  in_nvec       = {1'b0, in_nvec_m1[VEC_W-1:0]} + 4'd1;
    wire [7:0]  in_res32_dirs = mode_r[21:14];

    // Stage 1 (ST_CHECK1): register x_last_off / out_last_off (breaks mul -> add -> add path)
    // Stage 2 (ST_CHECK2): register end-offset comparisons & scalar range checks
    // Stage 3 (ST_CHECK3): pure shallow compare cfg_ok + geometry multiply
    wire [20:0] x_last_off    = {4'd0, in_x_act} + (in_nvec_m1[VEC_W-1:0] * in_x_stride);
    wire [20:0] out_last_off  = {4'd0, in_out_act} + (in_nvec_m1[VEC_W-1:0] * in_out_stride);
    reg  [20:0] x_last_off_r;
    reg  [20:0] out_last_off_r;

    wire [21:0] x_end_byte    = {1'b0, x_last_off_r}   + {10'd0, in_cols[11:0]};
    wire [21:0] out_end_o8    = {1'b0, out_last_off_r} + {6'd0, in_rows[15:0]};
    wire [21:0] out_end_o16   = {1'b0, out_last_off_r} + {5'd0, in_rows[15:0], 1'b0};
    wire [21:0] out_end_res32 = {1'b0, out_last_off_r} + {4'd0, in_rows[15:0], 2'b00};
    wire [17:0] out_end_am    = {1'b0, in_out_act} + ((in_nvec_m1 >= 4'd4) ? 18'd32 : 18'd16);

    // Registered between ST_CHECK1 and ST_CHECK2 to break arg* -> multiply -> bounds -> CE fanout
    reg [21:0] x_end_byte_r;
    reg [21:0] out_end_o8_r;
    reg [21:0] out_end_o16_r;
    reg [21:0] out_end_res32_r;
    reg [17:0] out_end_am_r;
    reg        base_ok_r;
    reg [15:0] in_rows_r;
    reg [8:0]  in_rec_beats_r;
    reg [3:0]  in_nvec_r;
    reg [7:0]  in_x_beats_r;
    reg [7:0]  in_w_beats_r;
    reg [7:0]  in_dp_beats_r;
    reg [2:0]  in_s_beats_r;

    wire out_cfg_ok =
        (in_epi == EPI_OUT8)   ? (in_out_act[3:0] == 4'd0 && (in_nvec_r == 4'd1 || in_out_stride[3:0] == 4'd0) && out_end_o8_r    <= ACT_BYTES[21:0]) :
        (in_epi == EPI_OUT16)  ? (in_out_act[3:0] == 4'd0 && (in_nvec_r == 4'd1 || in_out_stride[3:0] == 4'd0) && out_end_o16_r   <= ACT_BYTES[21:0]) :
        (in_epi == EPI_RES)    ? (in_out_act[3:0] == 4'd0 && (in_nvec_r == 4'd1 || in_out_stride[3:0] == 4'd0) && out_end_o16_r   <= ACT_BYTES[21:0]) :
        (in_epi == EPI_RES32)  ? (in_out_act[3:0] == 4'd0 && (in_nvec_r == 4'd1 || in_out_stride[3:0] == 4'd0) && out_end_res32_r <= ACT_BYTES[21:0]) :
        (in_epi == EPI_OUT32)  ? (in_ddr_out[3:0] == 4'd0) :
        (in_epi == EPI_ARGMAX) ? (in_out_act[3:0] == 4'd0 && out_end_am_r <= ACT_BYTES[17:0]) :
                                 1'b0;

    wire cfg_ok = base_ok_r &&
                  (x_end_byte_r <= ACT_BYTES[21:0]) &&
                  out_cfg_ok;

    // Precomputed record geometry
    reg        cfg_is_int6_r;
    reg [7:0]  x_beats_r;     // 2..128
    reg [7:0]  w_beats_r;     // 1..64 (int4), 2..96 (int6), or 2..128 (int8)
    reg [7:0]  w_beats_m1_r;  // datapath beats - 1 (1..63 int4, 1..127 int6/int8)
    reg [15:0] rows_m1_r;
    reg [2:0]  scale_beats_r; // 0..4
    reg [1:0]  gshift_c_r;
    reg [31:0] w_ddr_r;
    reg [31:0] ddr_out_r;
    reg [16:0] x_act_r;
    reg [15:0] x_stride_r;
    reg [23:0] total_rd_beats_r;
    reg [23:0] total_wr_beats_r;

    // Combinational geometry calculation: stage 1 (ST_CHECK1) slices; stage 2 (ST_CHECK2) multiplies
    wire [7:0]  in_x_beats    = in_cols[11:4];
    wire [9:0]  in_x_beats_x3 = {1'b0, in_x_beats, 1'b0} + {2'b0, in_x_beats};
    wire [9:0]  in_x_beats_p3 = in_x_beats_x3 + 10'd3;
    wire [7:0]  in_w6_beats   = in_x_beats_p3[9:2];
    wire [7:0]  in_w_beats    = in_is_int4 ? {1'b0, in_cols[11:5]} :
                                in_is_int6 ? in_w6_beats :
                                             in_cols[11:4];
    wire [7:0]  in_dp_beats   = in_is_int4 ? {1'b0, in_cols[11:5]} : in_cols[11:4];
    wire [6:0]  in_ngrp    = (in_gshift_c == 2'd0) ? in_cols[11:5] :
                             (in_gshift_c == 2'd1) ? {1'b0, in_cols[11:6]} :
                                                     {2'b0, in_cols[11:7]};
    wire [6:0]  in_ngrp_p15 = in_ngrp + 7'd15;
    wire [2:0]  in_s_beats = in_is_int4 ? in_ngrp_p15[6:4] : 3'd0;
    wire [8:0]  in_rec_beats = 9'd1 + {6'd0, in_s_beats} + {1'b0, in_w_beats};
    wire [23:0] in_tot_rd_s2  = in_rows_r * in_rec_beats_r;
    wire [19:0] in_tot_elems_s2 = in_rows_r * in_nvec_r;
    wire [19:0] in_tot_elems_p3_s2 = in_tot_elems_s2 + 20'd3;
    wire [23:0] in_tot_wr_s2  = {6'd0, in_tot_elems_p3_s2[19:2]};

    // FSM registers
    reg [2:0]        state;
    reg [1:0]        beat_phase;
    reg              rd_cmd_sent;
    reg              wr_cmd_sent;

    // X preload registers (1-cycle SRAM read latency)
    reg [VEC_W-1:0]  ld_vec_r;
    reg [7:0]        ld_beat_r;
    reg [ACT_AW-1:0] ld_sram_addr_r;
    reg [ACT_AW-1:0] ld_vec_base_r;
    reg              ld_issue_done;
    reg              ld_rd_valid;
    reg [VEC_W-1:0]  ld_rd_vec;
    reg [6:0]        ld_rd_beat;
    reg              ld_rd_valid2;
    reg [VEC_W-1:0]  ld_rd_vec2;
    reg [6:0]        ld_rd_beat2;
    (* keep = "true" *) reg [127:0] x_sram_cap_r;

    // Stream parsing registers & W6 streaming unpacker
    reg [15:0]        cur_row_r;
    reg               cur_row_last_r;
    reg [1:0]         scale_idx_r;
    reg [6:0]         w_idx_r;
    reg signed [31:0] cur_m_r;
    reg [31:0]        cur_s_r;
    reg               feed_valid_r;
    reg [127:0]       feed_w_beat_r;

    wire         w6_en       = (state == ST_STREAM) && (beat_phase == PH_WEIGHT) && cfg_is_int6_r;
    wire         w6_row_last = ({1'b0, w_idx_r} == w_beats_m1_r);
    wire         w6_in_ready;
    wire         w6_fire;
    wire         w6_out_valid;
    wire [127:0] w6_out_data;

    weight_unpack_w6 u_w6_unpack (
        .clk        (clk),
        .rst_n      (rst_n),
        .clr_i      (cfg_start_pulse_o),
        .en_i       (w6_en),
        .bp_i       (epi_bp_i),
        .row_last_i (w6_row_last),
        .in_valid_i (rd_out_valid_i),
        .in_data_i  (rd_out_data_i),
        .in_ready_o (w6_in_ready),
        .fire_o     (w6_fire),
        .out_valid_o(w6_out_valid),
        .out_data_o (w6_out_data)
    );

    assign feed_valid_o  = cfg_is_int6_r ? w6_out_valid : feed_valid_r;
    assign feed_w_beat_o = cfg_is_int6_r ? w6_out_data  : feed_w_beat_r;

    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = (state == ST_STREAM) && !epi_bp_i &&
                                 (!cfg_is_int6_r || (beat_phase != PH_WEIGHT) || w6_in_ready);

    assign x_sram_rd_en_o   = (state == ST_LOAD_X) && !ld_issue_done;
    assign x_sram_rd_addr_o = ld_sram_addr_r;

    // Group index and boundaries (zero-divider bit slicing)
    reg [5:0] cur_grp_idx;
    reg       cur_grp_first;
    reg       cur_grp_last;

    always @(*) begin
        case (gshift_c_r)
            2'd0: begin
                cur_grp_idx   = w_idx_r[5:0];
                cur_grp_first = 1'b1;
                cur_grp_last  = 1'b1;
            end
            2'd1: begin
                cur_grp_idx   = w_idx_r[6:1];
                cur_grp_first = ~w_idx_r[0];
                cur_grp_last  =  w_idx_r[0];
            end
            default: begin
                cur_grp_idx   = {1'b0, w_idx_r[6:2]};
                cur_grp_first = (w_idx_r[1:0] == 2'd0);
                cur_grp_last  = (w_idx_r[1:0] == 2'd3);
            end
        endcase
    end

    wire need_wr_dma = (cfg_epi_o == EPI_OUT32);
    wire rd_fire     = rd_out_valid_i && rd_out_ready_o;

    always @(posedge clk) begin
        if (!rst_n) begin
            state                <= ST_IDLE;
            op_r                 <= 6'd0;
            mode_r               <= 32'd0;
            res32_shifts_r       <= 32'd0;
            arg0_r               <= 64'd0;
            arg1_r               <= 64'd0;
            arg2_r               <= 64'd0;
            x_last_off_r         <= 21'd0;
            out_last_off_r       <= 21'd0;
            x_end_byte_r         <= 22'd0;
            out_end_o8_r         <= 22'd0;
            out_end_o16_r        <= 22'd0;
            out_end_res32_r      <= 22'd0;
            out_end_am_r         <= 18'd0;
            base_ok_r            <= 1'b0;
            in_rows_r            <= 16'd0;
            in_rec_beats_r       <= 9'd0;
            in_nvec_r            <= 4'd0;
            in_x_beats_r         <= 8'd0;
            in_w_beats_r         <= 8'd0;
            in_dp_beats_r        <= 8'd0;
            in_s_beats_r         <= 3'd0;
            beat_phase           <= PH_HDR;
            done_o               <= 1'b0;
            result_o             <= 32'd0;
            cfg_is_int4_o        <= 1'b0;
            cfg_is_int6_r        <= 1'b0;
            cfg_epi_o            <= 3'd0;
            cfg_nvec_m1_o        <= {VEC_W{1'b0}};
            cfg_rows_o           <= 16'd0;
            cfg_out_act_o        <= 17'd0;
            cfg_out_stride_o     <= 16'd0;
            cfg_res32_shifts_o   <= 40'd0;
            cfg_start_pulse_o    <= 1'b0;
            x_beats_r            <= 8'd0;
            w_beats_r            <= 8'd0;
            w_beats_m1_r         <= 8'd0;
            rows_m1_r            <= 16'd0;
            scale_beats_r        <= 3'd0;
            gshift_c_r           <= 2'd0;
            w_ddr_r              <= 32'd0;
            ddr_out_r            <= 32'd0;
            x_act_r              <= 17'd0;
            x_stride_r           <= 16'd0;
            total_rd_beats_r     <= 24'd0;
            total_wr_beats_r     <= 24'd0;
            rd_cmd_valid_o       <= 1'b0;
            rd_cmd_addr_o        <= 32'd0;
            rd_cmd_row_beats_o   <= 24'd0;
            wr_cmd_valid_o       <= 1'b0;
            wr_cmd_addr_o        <= 32'd0;
            wr_cmd_total_beats_o <= 24'd0;
            rd_cmd_sent          <= 1'b0;
            wr_cmd_sent          <= 1'b0;
            ld_vec_r             <= {VEC_W{1'b0}};
            ld_beat_r            <= 8'd0;
            ld_sram_addr_r       <= {ACT_AW{1'b0}};
            ld_vec_base_r        <= {ACT_AW{1'b0}};
            ld_issue_done        <= 1'b0;
            ld_rd_valid          <= 1'b0;
            ld_rd_vec            <= {VEC_W{1'b0}};
            ld_rd_beat           <= 7'd0;
            ld_rd_valid2         <= 1'b0;
            ld_rd_vec2           <= {VEC_W{1'b0}};
            ld_rd_beat2          <= 7'd0;
            x_sram_cap_r         <= 128'd0;
            x_wr_en_o            <= 1'b0;
            x_wr_vec_o           <= {VEC_W{1'b0}};
            x_wr_beat_o          <= 7'd0;
            x_wr_data_o          <= 128'd0;
            scale_wr_en_o        <= 1'b0;
            scale_wr_idx_o       <= 2'd0;
            scale_wr_data_o      <= 128'd0;
            feed_valid_r         <= 1'b0;
            feed_w_beat_r        <= 128'd0;
            feed_w_beat_idx_o    <= 7'd0;
            feed_row_idx_o       <= 16'd0;
            feed_row_m_o         <= 32'sd0;
            feed_row_s_o         <= 32'd0;
            feed_grp_idx_o       <= 6'd0;
            feed_grp_first_o     <= 1'b0;
            feed_grp_last_o      <= 1'b0;
            feed_row_first_o     <= 1'b0;
            feed_row_last_o      <= 1'b0;
            cur_row_r            <= 16'd0;
            cur_row_last_r       <= 1'b0;
            scale_idx_r          <= 2'd0;
            w_idx_r              <= 7'd0;
            cur_m_r              <= 32'sd0;
            cur_s_r              <= 32'd0;
        end else begin
            done_o            <= 1'b0;
            cfg_start_pulse_o <= 1'b0;
            x_wr_en_o         <= 1'b0;
            scale_wr_en_o     <= 1'b0;
            feed_valid_r      <= 1'b0;
            x_sram_cap_r      <= x_sram_rd_data_i;

            case (state)
                ST_IDLE: begin
                    rd_cmd_valid_o <= 1'b0;
                    wr_cmd_valid_o <= 1'b0;
                    rd_cmd_sent    <= 1'b0;
                    wr_cmd_sent    <= 1'b0;

                    if (start_i) begin
                        op_r           <= op_i;
                        mode_r         <= mode_i;
                        res32_shifts_r <= res32_shifts_i;
                        arg0_r         <= arg0_i;
                        arg1_r         <= arg1_i;
                        arg2_r         <= arg2_i;
                        state          <= ST_CHECK1;
                    end
                end

                ST_CHECK1: begin
                    // Stage 1: register offset multiplies & static config (breaks mul -> add -> add)
                    x_last_off_r    <= x_last_off;
                    out_last_off_r  <= out_last_off;
                    in_rows_r       <= in_rows[15:0];
                    in_rec_beats_r  <= in_rec_beats;
                    in_nvec_r       <= in_nvec;
                    in_x_beats_r    <= in_x_beats;
                    in_w_beats_r    <= in_w_beats;
                    in_dp_beats_r   <= in_dp_beats;
                    in_s_beats_r    <= in_s_beats;

                    // Pre-latch static config unconditionally (zero CE fanout from cfg_ok)
                    cfg_is_int4_o    <= in_is_int4;
                    cfg_is_int6_r    <= in_is_int6;
                    cfg_epi_o        <= in_epi;
                    cfg_nvec_m1_o    <= in_nvec_m1[VEC_W-1:0];
                    cfg_rows_o       <= in_rows[15:0];
                    cfg_out_act_o      <= in_out_act;
                    cfg_out_stride_o   <= in_out_stride;
                    cfg_res32_shifts_o <= {in_res32_dirs, res32_shifts_r};
                    w_ddr_r            <= in_w_ddr;
                    ddr_out_r        <= in_ddr_out;
                    x_act_r          <= in_x_act;
                    x_stride_r       <= in_x_stride;
                    gshift_c_r       <= in_gshift_c;

                    ld_vec_r       <= {VEC_W{1'b0}};
                    ld_beat_r      <= 8'd0;
                    ld_sram_addr_r <= in_x_act[ACT_AW+3:4];
                    ld_vec_base_r  <= in_x_act[ACT_AW+3:4];
                    ld_issue_done  <= 1'b0;
                    ld_rd_valid    <= 1'b0;
                    ld_rd_valid2   <= 1'b0;

                    cur_row_r   <= 16'd0;
                    scale_idx_r <= 2'd0;
                    w_idx_r     <= 7'd0;
                    beat_phase  <= PH_HDR;

                    state <= ST_CHECK2;
                end

                ST_CHECK2: begin
                    // Stage 2: register end-offset sums & base scalar checks before bounds compare
                    x_end_byte_r    <= x_end_byte;
                    out_end_o8_r    <= out_end_o8;
                    out_end_o16_r   <= out_end_o16;
                    out_end_res32_r <= out_end_res32;
                    out_end_am_r    <= out_end_am;
                    base_ok_r       <= (op_r == 6'd0) &&
                                       (in_epi <= EPI_RES32) &&
                                       !(in_is_int4 && in_is_int6) &&
                                       (!in_is_int4 || in_gshift_c <= 2'd2) &&
                                       (in_nvec_m1 < NVEC[3:0]) &&
                                       (in_rows >= 32'd1 && in_rows <= 32'd65535) &&
                                       (in_cols >= 32'd32 && in_cols <= 32'd2048 && in_cols[4:0] == 5'd0) &&
                                       (in_w_ddr[3:0] == 4'd0) &&
                                       (in_x_act[3:0] == 4'd0) &&
                                       (in_nvec_r == 4'd1 || in_x_stride[3:0] == 4'd0);
                    state           <= ST_CHECK3;
                end

                ST_CHECK3: begin
                    x_beats_r        <= in_x_beats_r;
                    w_beats_r        <= in_w_beats_r;
                    w_beats_m1_r     <= in_dp_beats_r - 8'd1;
                    rows_m1_r        <= in_rows_r - 16'd1;
                    cur_row_last_r   <= (in_rows_r <= 16'd1);
                    scale_beats_r    <= in_s_beats_r;
                    total_rd_beats_r <= in_tot_rd_s2;
                    total_wr_beats_r <= in_tot_wr_s2;

                    if (!cfg_ok) begin
                        done_o   <= 1'b1;
                        result_o <= STATUS_BAD;
                        state    <= ST_IDLE;
                    end else begin
                        cfg_start_pulse_o <= 1'b1;
                        state             <= ST_LOAD_X;
                    end
                end

                ST_LOAD_X: begin
                    // Overlap AXI4 read (and Out32 write) DMA launch with act_sram -> x_buf preload.
                    // rd_out_ready_o stays 0 during ST_LOAD_X so prefetched beats buffer safely in axi_rd_dma.
                    if (!rd_cmd_sent) begin
                        if (!rd_cmd_valid_o) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= w_ddr_r;
                            rd_cmd_row_beats_o <= total_rd_beats_r;
                        end else if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o <= 1'b0;
                            rd_cmd_sent    <= 1'b1;
                        end
                    end

                    if (need_wr_dma && !wr_cmd_sent) begin
                        if (!wr_cmd_valid_o) begin
                            wr_cmd_valid_o       <= 1'b1;
                            wr_cmd_addr_o        <= ddr_out_r;
                            wr_cmd_total_beats_o <= total_wr_beats_r;
                        end else if (wr_cmd_ready_i) begin
                            wr_cmd_valid_o <= 1'b0;
                            wr_cmd_sent    <= 1'b1;
                        end
                    end

                    // 2-stage SRAM read capture (Edge 1: act_sram, Edge 2: x_sram_cap_r, Edge 3: x_wr_data_o)
                    if (ld_rd_valid2) begin
                        x_wr_en_o   <= 1'b1;
                        x_wr_vec_o  <= ld_rd_vec2;
                        x_wr_beat_o <= ld_rd_beat2;
                        x_wr_data_o <= x_sram_cap_r;
                    end
                    ld_rd_valid2 <= ld_rd_valid;
                    ld_rd_vec2   <= ld_rd_vec;
                    ld_rd_beat2  <= ld_rd_beat;

                    // Issue next SRAM read
                    if (!ld_issue_done) begin
                        ld_rd_valid <= 1'b1;
                        ld_rd_vec   <= ld_vec_r;
                        ld_rd_beat  <= ld_beat_r[6:0];

                        if (ld_beat_r + 8'd1 >= x_beats_r) begin
                            if (ld_vec_r == cfg_nvec_m1_o) begin
                                ld_issue_done <= 1'b1;
                            end else begin
                                ld_vec_r       <= ld_vec_r + {{(VEC_W-1){1'b0}}, 1'b1};
                                ld_beat_r      <= 8'd0;
                                ld_vec_base_r  <= ld_vec_base_r + {1'b0, x_stride_r[15:4]};
                                ld_sram_addr_r <= ld_vec_base_r + {1'b0, x_stride_r[15:4]};
                            end
                        end else begin
                            ld_beat_r      <= ld_beat_r + 8'd1;
                            ld_sram_addr_r <= ld_sram_addr_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                        end
                    end else begin
                        ld_rd_valid <= 1'b0;
                        if (!ld_rd_valid && !ld_rd_valid2) begin
                            if ((rd_cmd_sent || (rd_cmd_valid_o && rd_cmd_ready_i)) &&
                                (!need_wr_dma || wr_cmd_sent || (wr_cmd_valid_o && wr_cmd_ready_i))) begin
                                state <= ST_STREAM;
                            end else begin
                                state <= ST_ISSUE_DMA;
                            end
                        end
                    end
                end

                ST_ISSUE_DMA: begin
                    if (!rd_cmd_sent) begin
                        if (!rd_cmd_valid_o) begin
                            rd_cmd_valid_o     <= 1'b1;
                            rd_cmd_addr_o      <= w_ddr_r;
                            rd_cmd_row_beats_o <= total_rd_beats_r;
                        end else if (rd_cmd_ready_i) begin
                            rd_cmd_valid_o <= 1'b0;
                            rd_cmd_sent    <= 1'b1;
                        end
                    end

                    if (need_wr_dma && !wr_cmd_sent) begin
                        if (!wr_cmd_valid_o) begin
                            wr_cmd_valid_o       <= 1'b1;
                            wr_cmd_addr_o        <= ddr_out_r;
                            wr_cmd_total_beats_o <= total_wr_beats_r;
                        end else if (wr_cmd_ready_i) begin
                            wr_cmd_valid_o <= 1'b0;
                            wr_cmd_sent    <= 1'b1;
                        end
                    end

                    if ((rd_cmd_sent || (rd_cmd_valid_o && rd_cmd_ready_i)) &&
                        (!need_wr_dma || wr_cmd_sent || (wr_cmd_valid_o && wr_cmd_ready_i))) begin
                        state <= ST_STREAM;
                    end
                end

                ST_STREAM: begin
                    if (cfg_is_int6_r && (beat_phase == PH_WEIGHT)) begin
                        if (w6_fire) begin
                            feed_w_beat_idx_o <= w_idx_r;
                            feed_row_idx_o    <= cur_row_r;
                            feed_row_m_o      <= cur_m_r;
                            feed_row_s_o      <= cur_s_r;
                            feed_grp_idx_o    <= cur_grp_idx;
                            feed_grp_first_o  <= cur_grp_first;
                            feed_grp_last_o   <= cur_grp_last;
                            feed_row_first_o  <= (w_idx_r == 7'd0);
                            feed_row_last_o   <= w6_row_last;

                            if (w6_row_last) begin
                                w_idx_r <= 7'd0;
                                if (cur_row_last_r) begin
                                    state <= ST_DRAIN;
                                end else begin
                                    cur_row_r      <= cur_row_r + 16'd1;
                                    cur_row_last_r <= (cur_row_r + 16'd1 == rows_m1_r);
                                    beat_phase     <= PH_HDR;
                                end
                            end else begin
                                w_idx_r <= w_idx_r + 7'd1;
                            end
                        end
                    end else if (rd_fire) begin
                        case (beat_phase)
                            PH_HDR: begin
                                cur_m_r     <= $signed(rd_out_data_i[31:0]);
                                cur_s_r     <= rd_out_data_i[63:32];
                                scale_idx_r <= 2'd0;
                                w_idx_r     <= 7'd0;
                                beat_phase  <= cfg_is_int4_o ? PH_SCALE : PH_WEIGHT;
                            end

                            PH_SCALE: begin
                                scale_wr_en_o   <= 1'b1;
                                scale_wr_idx_o  <= scale_idx_r;
                                scale_wr_data_o <= rd_out_data_i;
                                if ({1'b0, scale_idx_r} + 3'd1 >= scale_beats_r) begin
                                    scale_idx_r <= 2'd0;
                                    w_idx_r     <= 7'd0;
                                    beat_phase  <= PH_WEIGHT;
                                end else begin
                                    scale_idx_r <= scale_idx_r + 2'd1;
                                end
                            end

                            PH_WEIGHT: begin
                                feed_valid_r      <= 1'b1;
                                feed_w_beat_r     <= rd_out_data_i;
                                feed_w_beat_idx_o <= w_idx_r;
                                feed_row_idx_o    <= cur_row_r;
                                feed_row_m_o      <= cur_m_r;
                                feed_row_s_o      <= cur_s_r;
                                feed_grp_idx_o    <= cur_grp_idx;
                                feed_grp_first_o  <= cur_grp_first;
                                feed_grp_last_o   <= cur_grp_last;
                                feed_row_first_o  <= (w_idx_r == 7'd0);
                                feed_row_last_o   <= ({1'b0, w_idx_r} == w_beats_m1_r);

                                if ({1'b0, w_idx_r} == w_beats_m1_r) begin
                                    w_idx_r <= 7'd0;
                                    if (cur_row_last_r) begin
                                        state <= ST_DRAIN;
                                    end else begin
                                        cur_row_r      <= cur_row_r + 16'd1;
                                        cur_row_last_r <= (cur_row_r + 16'd1 == rows_m1_r);
                                        beat_phase     <= PH_HDR;
                                    end
                                end else begin
                                    w_idx_r <= w_idx_r + 7'd1;
                                end
                            end

                            default: begin
                                beat_phase <= PH_HDR;
                            end
                        endcase
                    end
                end

                ST_DRAIN: begin
                    if (!dp_busy_i && !epi_busy_i && !rd_busy_i && (!need_wr_dma || !wr_busy_i)) begin
                        done_o <= 1'b1;
                        if (rd_err_i || (need_wr_dma && wr_err_i)) begin
                            result_o <= STATUS_ERR;
                        end else if (cfg_epi_o == EPI_ARGMAX) begin
                            result_o <= {2'd0, epi_argmax_r0_i[29:0]};
                        end else begin
                            result_o <= STATUS_OK;
                        end
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
