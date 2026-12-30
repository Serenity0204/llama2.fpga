`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Linear engine datapath (NPU v6):
//   - NVEC=8 local activation buffers (even/odd banked for 2-beat int4 reads)
//   - 64-byte int4 group scale register buffer
//   - NVEC/2=4 pipelined mac_lanes_pair DSP48E1 SIMD instances
//     (128 int8 MACs/cycle, 256 int4 MACs/cycle, 1 weight beat/cycle throughput)
//   - 4-stage metadata delay matching mac_lanes_pair latency
//   - 3-stage group-scale multiply & int32 accumulator pipeline
//////////////////////////////////////////////////////////////////////////////////

module linear_datapath #(
    parameter integer NVEC  = 8,
    parameter integer VEC_W = (NVEC > 1) ? $clog2(NVEC) : 1
) (
    input  wire                clk,
    input  wire                rst_n,

    input  wire                cfg_is_int4_i,
    input  wire [VEC_W-1:0]    cfg_nvec_m1_i,

    // Preload ports
    input  wire                x_wr_en_i,
    input  wire [VEC_W-1:0]    x_wr_vec_i,
    input  wire [6:0]          x_wr_beat_i,
    input  wire [127:0]        x_wr_data_i,

    input  wire                scale_wr_en_i,
    input  wire [1:0]          scale_wr_idx_i,
    input  wire [127:0]        scale_wr_data_i,

    // Streaming weight beat input
    input  wire                feed_valid_i,
    input  wire [127:0]        feed_w_beat_i,
    input  wire [6:0]          feed_w_beat_idx_i,
    input  wire [15:0]         feed_row_idx_i,
    input  wire signed [31:0]  feed_row_m_i,
    input  wire [31:0]         feed_row_s_i,
    input  wire [5:0]          feed_grp_idx_i,
    input  wire                feed_grp_first_i,
    input  wire                feed_grp_last_i,
    input  wire                feed_row_first_i,
    input  wire                feed_row_last_i,

    // Completed row output to epilogue
    output reg                 row_out_valid_o,
    output reg  [NVEC*32-1:0]  row_out_acc_o,
    output reg  signed [31:0]  row_out_m_o,
    output reg  [31:0]         row_out_s_o,
    output reg  [15:0]         row_out_idx_o,

    output wire                busy_o
);

    localparam integer NPAIRS = NVEC / 2;

    // ------------------------------------------------------------------------
    // Group scale buffer (64 x uint8, zero-latency read on feed cycle)
    // ------------------------------------------------------------------------
    reg [7:0] scale_buf [0:63];

    integer sb;
    always @(posedge clk) begin
        if (scale_wr_en_i) begin
            for (sb = 0; sb < 16; sb = sb + 1) begin
                scale_buf[{scale_wr_idx_i, 4'd0} + sb[5:0]] <= scale_wr_data_i[8*sb +: 8];
            end
        end
    end

    // ------------------------------------------------------------------------
    // Alignment stage a0: sync-read x_buf even/odd banks alongside weight beat
    // Alignment stage a1: register muxed x_buf BRAM outputs before mac_lanes_pair
    // ------------------------------------------------------------------------
    wire [5:0] x_rd_addr = cfg_is_int4_i ? feed_w_beat_idx_i[5:0] : feed_w_beat_idx_i[6:1];

    reg               v_a0;
    reg [127:0]       w_beat_a0;
    (* max_fanout = 16 *) reg is_int4_a0;
    (* max_fanout = 16 *) reg x_odd_sel_a0;
    reg [7:0]         scale_a0;
    reg [15:0]        row_idx_a0;
    reg signed [31:0] m_a0;
    reg [31:0]        s_a0;
    reg [5:0]         grp_idx_a0;
    reg               grp_first_a0;
    reg               grp_last_a0;
    reg               row_first_a0;
    reg               row_last_a0;

    reg               v_a1;
    reg [127:0]       w_beat_a1;
    reg               is_int4_a1;
    reg [7:0]         scale_a1;
    reg [15:0]        row_idx_a1;
    reg signed [31:0] m_a1;
    reg [31:0]        s_a1;
    reg [5:0]         grp_idx_a1;
    reg               grp_first_a1;
    reg               grp_last_a1;
    reg               row_first_a1;
    reg               row_last_a1;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_a0         <= 1'b0;
            w_beat_a0    <= 128'd0;
            is_int4_a0   <= 1'b0;
            x_odd_sel_a0 <= 1'b0;
            scale_a0     <= 8'd0;
            row_idx_a0   <= 16'd0;
            m_a0         <= 32'sd0;
            s_a0         <= 32'd0;
            grp_idx_a0   <= 6'd0;
            grp_first_a0 <= 1'b0;
            grp_last_a0  <= 1'b0;
            row_first_a0 <= 1'b0;
            row_last_a0  <= 1'b0;
            v_a1         <= 1'b0;
            w_beat_a1    <= 128'd0;
            is_int4_a1   <= 1'b0;
            scale_a1     <= 8'd0;
            row_idx_a1   <= 16'd0;
            m_a1         <= 32'sd0;
            s_a1         <= 32'd0;
            grp_idx_a1   <= 6'd0;
            grp_first_a1 <= 1'b0;
            grp_last_a1  <= 1'b0;
            row_first_a1 <= 1'b0;
            row_last_a1  <= 1'b0;
        end else begin
            // Free-running metadata/data regs cut feed_valid_o & v_a0 CE fanout dramatically;
            // v_a0 / v_a1 qualify all downstream state updates.
            v_a0         <= feed_valid_i;
            w_beat_a0    <= feed_w_beat_i;
            is_int4_a0   <= cfg_is_int4_i;
            x_odd_sel_a0 <= feed_w_beat_idx_i[0];
            scale_a0     <= scale_buf[feed_grp_idx_i];
            row_idx_a0   <= feed_row_idx_i;
            m_a0         <= feed_row_m_i;
            s_a0         <= feed_row_s_i;
            grp_idx_a0   <= feed_grp_idx_i;
            grp_first_a0 <= feed_grp_first_i;
            grp_last_a0  <= feed_grp_last_i;
            row_first_a0 <= feed_row_first_i;
            row_last_a0  <= feed_row_last_i;

            v_a1         <= v_a0;
            w_beat_a1    <= w_beat_a0;
            is_int4_a1   <= is_int4_a0;
            scale_a1     <= scale_a0;
            row_idx_a1   <= row_idx_a0;
            m_a1         <= m_a0;
            s_a1         <= s_a0;
            grp_idx_a1   <= grp_idx_a0;
            grp_first_a1 <= grp_first_a0;
            grp_last_a1  <= grp_last_a0;
            row_first_a1 <= row_first_a0;
            row_last_a1  <= row_last_a0;
        end
    end

    // ------------------------------------------------------------------------
    // NVEC/2 pairs of banked activation buffers + DSP48E1 SIMD mac_lanes_pair
    // ------------------------------------------------------------------------
    wire               mac_valid [0:NPAIRS-1];
    wire signed [21:0] mac_sum   [0:NVEC-1];

    genvar p;
    generate
        for (p = 0; p < NPAIRS; p = p + 1) begin : gen_pair
            localparam [VEC_W-1:0] IDX0 = 2 * p;
            localparam [VEC_W-1:0] IDX1 = 2 * p + 1;

            (* ram_style = "block" *) reg [127:0] x0_even [0:63];
            (* ram_style = "block" *) reg [127:0] x0_odd  [0:63];
            (* ram_style = "block" *) reg [127:0] x1_even [0:63];
            (* ram_style = "block" *) reg [127:0] x1_odd  [0:63];
            reg [127:0] x0_even_q, x0_odd_q;
            reg [127:0] x1_even_q, x1_odd_q;

            wire wr0_even = x_wr_en_i && (x_wr_vec_i == IDX0) && !x_wr_beat_i[0];
            wire wr0_odd  = x_wr_en_i && (x_wr_vec_i == IDX0) &&  x_wr_beat_i[0];
            wire wr1_even = x_wr_en_i && (x_wr_vec_i == IDX1) && !x_wr_beat_i[0];
            wire wr1_odd  = x_wr_en_i && (x_wr_vec_i == IDX1) &&  x_wr_beat_i[0];

            always @(posedge clk) begin
                if (wr0_even) x0_even[x_wr_beat_i[6:1]] <= x_wr_data_i;
                if (wr0_odd)  x0_odd[x_wr_beat_i[6:1]]  <= x_wr_data_i;
                if (wr1_even) x1_even[x_wr_beat_i[6:1]] <= x_wr_data_i;
                if (wr1_odd)  x1_odd[x_wr_beat_i[6:1]]  <= x_wr_data_i;
                if (feed_valid_i) begin
                    x0_even_q <= x0_even[x_rd_addr];
                    x0_odd_q  <= x0_odd[x_rd_addr];
                    x1_even_q <= x1_even[x_rd_addr];
                    x1_odd_q  <= x1_odd[x_rd_addr];
                end
            end

            wire lane0_act = (IDX0 <= cfg_nvec_m1_i);
            wire lane1_act = (IDX1 <= cfg_nvec_m1_i);

            wire [127:0] x0_b0 = lane0_act ? (is_int4_a0 ? x0_even_q : (x_odd_sel_a0 ? x0_odd_q : x0_even_q)) : 128'd0;
            wire [127:0] x0_b1 = lane0_act ? x0_odd_q : 128'd0;
            wire [127:0] x1_b0 = lane1_act ? (is_int4_a0 ? x1_even_q : (x_odd_sel_a0 ? x1_odd_q : x1_even_q)) : 128'd0;
            wire [127:0] x1_b1 = lane1_act ? x1_odd_q : 128'd0;

            reg [127:0] x0_b0_a1, x0_b1_a1, x1_b0_a1, x1_b1_a1;
            always @(posedge clk) begin
                if (!rst_n) begin
                    x0_b0_a1 <= 128'd0;
                    x0_b1_a1 <= 128'd0;
                    x1_b0_a1 <= 128'd0;
                    x1_b1_a1 <= 128'd0;
                end else begin
                    x0_b0_a1 <= x0_b0;
                    x0_b1_a1 <= x0_b1;
                    x1_b0_a1 <= x1_b0;
                    x1_b1_a1 <= x1_b1;
                end
            end

            mac_lanes_pair u_mac_pair (
                .clk       (clk),
                .rst_n     (rst_n),
                .valid_i   (v_a1),
                .is_int4_i (is_int4_a1),
                .w_beat_i  (w_beat_a1),
                .x0_beat0_i(x0_b0_a1),
                .x0_beat1_i(x0_b1_a1),
                .x1_beat0_i(x1_b0_a1),
                .x1_beat1_i(x1_b1_a1),
                .valid_o   (mac_valid[p]),
                .sum0_o    (mac_sum[2*p]),
                .sum1_o    (mac_sum[2*p+1])
            );
        end
    endgenerate

    // ------------------------------------------------------------------------
    // Metadata delay matching mac_lanes_pair 7-cycle latency (m0..m6)
    // ------------------------------------------------------------------------
    reg [6:0]         v_m;
    reg               is_int4_m   [0:6];
    reg [7:0]         scale_m     [0:6];
    reg [15:0]        row_idx_m   [0:6];
    reg signed [31:0] m_m         [0:6];
    reg [31:0]        s_m         [0:6];
    reg [5:0]         grp_idx_m   [0:6];
    (* shreg_extract = "no" *) reg               grp_first_m [0:6];
    (* shreg_extract = "no" *) reg               grp_last_m  [0:6];
    (* shreg_extract = "no" *) reg               row_first_m [0:6];
    (* shreg_extract = "no" *) reg               row_last_m  [0:6];

    integer st;
    always @(posedge clk) begin
        if (!rst_n) begin
            v_m <= 7'd0;
            for (st = 0; st < 7; st = st + 1) begin
                is_int4_m[st]   <= 1'b0;
                scale_m[st]     <= 8'd0;
                row_idx_m[st]   <= 16'd0;
                m_m[st]         <= 32'sd0;
                s_m[st]         <= 32'd0;
                grp_idx_m[st]   <= 6'd0;
                grp_first_m[st] <= 1'b0;
                grp_last_m[st]  <= 1'b0;
                row_first_m[st] <= 1'b0;
                row_last_m[st]  <= 1'b0;
            end
        end else begin
            v_m[0]         <= v_a1;
            is_int4_m[0]   <= is_int4_a1;
            scale_m[0]     <= scale_a1;
            row_idx_m[0]   <= row_idx_a1;
            m_m[0]         <= m_a1;
            s_m[0]         <= s_a1;
            grp_idx_m[0]   <= grp_idx_a1;
            grp_first_m[0] <= grp_first_a1;
            grp_last_m[0]  <= grp_last_a1;
            row_first_m[0] <= row_first_a1;
            row_last_m[0]  <= row_last_a1;

            for (st = 1; st < 7; st = st + 1) begin
                v_m[st]         <= v_m[st-1];
                is_int4_m[st]   <= is_int4_m[st-1];
                scale_m[st]     <= scale_m[st-1];
                row_idx_m[st]   <= row_idx_m[st-1];
                m_m[st]         <= m_m[st-1];
                s_m[st]         <= s_m[st-1];
                grp_idx_m[st]   <= grp_idx_m[st-1];
                grp_first_m[st] <= grp_first_m[st-1];
                grp_last_m[st]  <= grp_last_m[st-1];
                row_first_m[st] <= row_first_m[st-1];
                row_last_m[st]  <= row_last_m[st-1];
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage s1: group sum accumulation
    // ------------------------------------------------------------------------
    reg signed [31:0] gsum_r [0:NVEC-1];
    (* dont_touch = "true" *) reg signed [31:0] gs_s1  [0:NVEC-1];
    reg               v_s1;
    (* max_fanout = 16 *) reg is_int4_s1;
    (* max_fanout = 16 *) reg [7:0] scale_s1;
    reg               emit_term_s1;
    reg               acc_first_s1;
    reg               acc_last_s1;
    reg [15:0]        row_idx_s1;
    reg signed [31:0] m_s1;
    reg [31:0]        s_s1;

    integer v;
    reg signed [31:0] sum_ext;
    reg signed [31:0] next_gsum;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s1         <= 1'b0;
            is_int4_s1   <= 1'b0;
            scale_s1     <= 8'd0;
            emit_term_s1 <= 1'b0;
            acc_first_s1 <= 1'b0;
            acc_last_s1  <= 1'b0;
            row_idx_s1   <= 16'd0;
            m_s1         <= 32'sd0;
            s_s1         <= 32'd0;
            for (v = 0; v < NVEC; v = v + 1) begin
                gsum_r[v] <= 32'sd0;
                gs_s1[v]  <= 32'sd0;
            end
        end else begin
            v_s1 <= mac_valid[0];
            if (mac_valid[0]) begin
                is_int4_s1   <= is_int4_m[6];
                scale_s1     <= scale_m[6];
                emit_term_s1 <= !is_int4_m[6] || grp_last_m[6];
                acc_first_s1 <= is_int4_m[6] ? (grp_idx_m[6] == 6'd0) : row_first_m[6];
                acc_last_s1  <= row_last_m[6];
                row_idx_s1   <= row_idx_m[6];
                m_s1         <= m_m[6];
                s_s1         <= s_m[6];

                for (v = 0; v < NVEC; v = v + 1) begin
                    sum_ext   = {{10{mac_sum[v][21]}}, mac_sum[v]};
                    next_gsum = (is_int4_m[6] && !grp_first_m[6]) ? (gsum_r[v] + sum_ext) : sum_ext;
                    if (is_int4_m[6]) begin
                        gsum_r[v] <= next_gsum;
                    end
                    gs_s1[v] <= next_gsum;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage s2a: split 32x9 into TWO independent non-cascaded DSP multiplies
    //            (eliminates 4.37 ns PCIN cascade -> +2.4 ns slack!)
    // Stage s2b: combine low 32 bits + int4/int8 select
    // ------------------------------------------------------------------------
    (* dont_touch = "true" *) reg [7:0] scale_s1_rep [0:NVEC-1];
    (* use_dsp = "yes" *) reg signed [24:0] prod_s2a_hi [0:NVEC-1];
    (* use_dsp = "yes" *) reg        [24:0] prod_s2a_lo [0:NVEC-1];
    reg signed [31:0] gs_s2a [0:NVEC-1];
    (* max_fanout = 16 *) reg v_s2a;
    reg               is_int4_s2a;
    reg               acc_first_s2a;
    reg               acc_last_s2a;
    reg [15:0]        row_idx_s2a;
    reg signed [31:0] m_s2a;
    reg [31:0]        s_s2a;

    reg signed [31:0] prod_s2 [0:NVEC-1];
    (* max_fanout = 16 *) reg v_s2;
    reg               acc_first_s2;
    reg               acc_last_s2;
    reg [15:0]        row_idx_s2;
    reg signed [31:0] m_s2;
    reg [31:0]        s_s2;

    reg [31:0] scaled_comb_v;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s2a         <= 1'b0;
            is_int4_s2a   <= 1'b0;
            acc_first_s2a <= 1'b0;
            acc_last_s2a  <= 1'b0;
            row_idx_s2a   <= 16'd0;
            m_s2a         <= 32'sd0;
            s_s2a         <= 32'd0;
            v_s2          <= 1'b0;
            acc_first_s2  <= 1'b0;
            acc_last_s2   <= 1'b0;
            row_idx_s2    <= 16'd0;
            m_s2          <= 32'sd0;
            s_s2          <= 32'd0;
            for (v = 0; v < NVEC; v = v + 1) begin
                scale_s1_rep[v] <= 8'd0;
                prod_s2a_hi[v]  <= 25'sd0;
                prod_s2a_lo[v]  <= 25'd0;
                gs_s2a[v]       <= 32'sd0;
                prod_s2[v]      <= 32'sd0;
            end
        end else begin
            if (mac_valid[0]) begin
                for (v = 0; v < NVEC; v = v + 1) begin
                    scale_s1_rep[v] <= scale_m[6];
                end
            end

            v_s2a         <= v_s1 && emit_term_s1;
            is_int4_s2a   <= is_int4_s1;
            acc_first_s2a <= acc_first_s1;
            acc_last_s2a  <= acc_last_s1;
            row_idx_s2a   <= row_idx_s1;
            m_s2a         <= m_s1;
            s_s2a         <= s_s1;
            for (v = 0; v < NVEC; v = v + 1) begin
                prod_s2a_hi[v] <= $signed(gs_s1[v][31:16]) * $signed({1'b0, scale_s1_rep[v]});
                prod_s2a_lo[v] <= {9'd0, gs_s1[v][15:0]} * {17'd0, scale_s1_rep[v]};
                gs_s2a[v]      <= gs_s1[v];
            end

            v_s2         <= v_s2a;
            acc_first_s2 <= acc_first_s2a;
            acc_last_s2  <= acc_last_s2a;
            row_idx_s2   <= row_idx_s2a;
            m_s2         <= m_s2a;
            s_s2         <= s_s2a;
            for (v = 0; v < NVEC; v = v + 1) begin
                scaled_comb_v = {prod_s2a_hi[v][15:0], 16'd0} + {7'd0, prod_s2a_lo[v]};
                prod_s2[v] <= is_int4_s2a ? $signed(scaled_comb_v) : gs_s2a[v];
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage s3: int32 accumulation and row emit
    // ------------------------------------------------------------------------
    reg signed [31:0] acc_r [0:NVEC-1];
    reg signed [31:0] acc_next;

    always @(posedge clk) begin
        if (!rst_n) begin
            row_out_valid_o <= 1'b0;
            row_out_acc_o   <= {(NVEC*32){1'b0}};
            row_out_m_o     <= 32'sd0;
            row_out_s_o     <= 32'd0;
            row_out_idx_o   <= 16'd0;
            for (v = 0; v < NVEC; v = v + 1) begin
                acc_r[v] <= 32'sd0;
            end
        end else begin
            row_out_valid_o <= 1'b0;
            if (v_s2) begin
                for (v = 0; v < NVEC; v = v + 1) begin
                    acc_next = (acc_first_s2 ? 32'sd0 : acc_r[v]) + prod_s2[v];
                    acc_r[v] <= acc_next;
                    row_out_acc_o[32*v +: 32] <= acc_next;
                end
                if (acc_last_s2) begin
                    row_out_valid_o <= 1'b1;
                    row_out_m_o     <= m_s2;
                    row_out_s_o     <= s_s2;
                    row_out_idx_o   <= row_idx_s2;
                end
            end
        end
    end

    assign busy_o = feed_valid_i || v_a0 || v_a1 || (v_m != 7'd0) || v_s1 || v_s2a || v_s2 || row_out_valid_o;

endmodule
