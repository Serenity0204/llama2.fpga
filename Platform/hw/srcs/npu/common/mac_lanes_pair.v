`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Dual-lane DSP48E1 SIMD dot-product beat datapath.
//
// Computes 2 vector lanes (0 and 1) sharing the SAME w_beat_i[127:0] in parallel:
//   - For each byte lane b = 0..15:
//       * Low / int8:  a_lo = x1_lo * 2^16 + x0_lo (signed 25b)
//                      b_lo = w_lo                 (signed 8b)
//                      p_lo = a_lo * b_lo          (1 DSP48E1)
//                      prod0_lo = $signed(p_lo[15:0])
//                      prod1_lo = $signed(p_lo[31:16]) + p_lo[15]
//       * High / int4: a_hi = x1_hi * 2^16 + x0_hi (signed 25b)
//                      b_hi = w_hi                 (signed 4b)
//                      p_hi = a_hi * b_hi          (1 DSP48E1)
//                      prod0_hi = $signed(p_hi[12:0])
//                      prod1_hi = $signed(p_hi[28:16]) + p_hi[15]
//   - Bit-exact for ALL signed 8-bit x0, x1, w in [-128..127] and int4 [-8..7].
//   - Uses 32 DSP48E1s per pair -> 128 DSP48E1s total for NVEC=8.
//
// Pipeline latency: 7 cycles (s1: A/B reg, m1: DSP M reg, s2: DSP P reg,
//                             s2b: sign-borrow reg, s3: 4-way pair sum,
//                             s4: 4-to-1 partial sums, s5: final sum).
// Throughput: 1 weight beat (2 vector lanes) per cycle.
//////////////////////////////////////////////////////////////////////////////////

module mac_lanes_pair (
    input  wire                clk,
    input  wire                rst_n,

    input  wire                valid_i,
    input  wire                is_int4_i,
    input  wire [127:0]        w_beat_i,
    input  wire [127:0]        x0_beat0_i,
    input  wire [127:0]        x0_beat1_i,
    input  wire [127:0]        x1_beat0_i,
    input  wire [127:0]        x1_beat1_i,

    output reg                 valid_o,
    output reg  signed [21:0]  sum0_o,
    output reg  signed [21:0]  sum1_o
);

    wire [255:0] x0_pair = {x0_beat1_i, x0_beat0_i};
    wire [255:0] x1_pair = {x1_beat1_i, x1_beat0_i};

    // Valid pipeline shift register (7 stages)
    reg v_s1, v_m1, v_s2, v_s2b, v_s3, v_s4;
    always @(posedge clk) begin
        if (!rst_n) begin
            v_s1    <= 1'b0;
            v_m1    <= 1'b0;
            v_s2    <= 1'b0;
            v_s2b   <= 1'b0;
            v_s3    <= 1'b0;
            v_s4    <= 1'b0;
            valid_o <= 1'b0;
        end else begin
            v_s1    <= valid_i;
            v_m1    <= v_s1;
            v_s2    <= v_m1;
            v_s2b   <= v_s2;
            v_s3    <= v_s2b;
            v_s4    <= v_s3;
            valid_o <= v_s4;
        end
    end

    // Per-byte-lane unpacked products from Stage 2 (DSP48E1 P registers)
    wire signed [15:0] prod0_lo [0:15];
    wire signed [15:0] prod1_lo [0:15];
    wire signed [12:0] prod0_hi [0:15];
    wire signed [12:0] prod1_hi [0:15];

    genvar b;
    generate
        for (b = 0; b < 16; b = b + 1) begin : gen_lane
            // Combinational operand selection for Stage 1
            wire signed [7:0] w_lo_s  = is_int4_i
                                        ? {{4{w_beat_i[8*b + 3]}}, w_beat_i[8*b +: 4]}
                                        : w_beat_i[8*b +: 8];
            wire signed [3:0] w_hi_s  = is_int4_i
                                        ? w_beat_i[8*b + 4 +: 4]
                                        : 4'sd0;
            wire signed [7:0] x0_lo_s = is_int4_i
                                        ? x0_pair[8*(2*b) +: 8]
                                        : x0_beat0_i[8*b +: 8];
            wire signed [7:0] x1_lo_s = is_int4_i
                                        ? x1_pair[8*(2*b) +: 8]
                                        : x1_beat0_i[8*b +: 8];
            wire signed [7:0] x0_hi_s = is_int4_i
                                        ? x0_pair[8*(2*b + 1) +: 8]
                                        : 8'sd0;
            wire signed [7:0] x1_hi_s = is_int4_i
                                        ? x1_pair[8*(2*b + 1) +: 8]
                                        : 8'sd0;

            // Dual-lane packing: a = x1 * 2^16 + x0 (signed 25-bit)
            wire signed [24:0] a_lo_c = $signed({x1_lo_s[7], x1_lo_s, 16'd0}) +
                                        $signed({{17{x0_lo_s[7]}}, x0_lo_s});
            wire signed [24:0] a_hi_c = $signed({x1_hi_s[7], x1_hi_s, 16'd0}) +
                                        $signed({{17{x0_hi_s[7]}}, x0_hi_s});

            // Stage 1: DSP48E1 A/B input registers (free-running; valid_o qualifies output)
            reg signed [24:0] a_lo_r;
            reg signed [7:0]  b_lo_r;
            reg signed [24:0] a_hi_r;
            reg signed [3:0]  b_hi_r;

            // Stage m1/s2: DSP48E1 M + P product registers (guarantees MREG=1, PREG=1)
            (* use_dsp = "yes" *) reg signed [31:0] m_lo_r;
            (* use_dsp = "yes" *) reg signed [28:0] m_hi_r;
            (* use_dsp = "yes" *) reg signed [31:0] p_lo_r;
            (* use_dsp = "yes" *) reg signed [28:0] p_hi_r;

            always @(posedge clk) begin
                if (!rst_n) begin
                    a_lo_r <= 25'sd0;
                    b_lo_r <= 8'sd0;
                    a_hi_r <= 25'sd0;
                    b_hi_r <= 4'sd0;
                    m_lo_r <= 32'sd0;
                    m_hi_r <= 29'sd0;
                    p_lo_r <= 32'sd0;
                    p_hi_r <= 29'sd0;
                end else begin
                    a_lo_r <= a_lo_c;
                    b_lo_r <= w_lo_s;
                    a_hi_r <= a_hi_c;
                    b_hi_r <= w_hi_s;
                    m_lo_r <= a_lo_r * b_lo_r;
                    m_hi_r <= a_hi_r * b_hi_r;
                    p_lo_r <= m_lo_r;
                    p_hi_r <= m_hi_r;
                end
            end

            // Exact sign-borrow unpack for both vector lanes
            assign prod0_lo[b] = $signed(p_lo_r[15:0]);
            assign prod1_lo[b] = $signed(p_lo_r[31:16]) + $signed({15'd0, p_lo_r[15]});
            assign prod0_hi[b] = $signed(p_hi_r[12:0]);
            assign prod1_hi[b] = $signed(p_hi_r[28:16]) + $signed({12'd0, p_hi_r[15]});
        end
    endgenerate

    // Stage 2b: register sign-borrow unpack outputs before pair reduction (breaks DSP P -> 4-way add)
    reg signed [15:0] prod0_lo_r [0:15];
    reg signed [15:0] prod1_lo_r [0:15];
    reg signed [12:0] prod0_hi_r [0:15];
    reg signed [12:0] prod1_hi_r [0:15];

    // Stage 3: pair sum into 8 partial sums per lane (signed 19-bit)
    reg signed [18:0] psum0_r [0:7];
    reg signed [18:0] psum1_r [0:7];

    integer g;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (g = 0; g < 16; g = g + 1) begin
                prod0_lo_r[g] <= 16'sd0;
                prod1_lo_r[g] <= 16'sd0;
                prod0_hi_r[g] <= 13'sd0;
                prod1_hi_r[g] <= 13'sd0;
            end
            for (g = 0; g < 8; g = g + 1) begin
                psum0_r[g] <= 19'sd0;
                psum1_r[g] <= 19'sd0;
            end
        end else begin
            // Free-running reduction stages eliminate v_s2/v_s2b CE routing fanout;
            // v_s* -> valid_o qualifies all downstream updates.
            for (g = 0; g < 16; g = g + 1) begin
                prod0_lo_r[g] <= prod0_lo[g];
                prod1_lo_r[g] <= prod1_lo[g];
                prod0_hi_r[g] <= prod0_hi[g];
                prod1_hi_r[g] <= prod1_hi[g];
            end
            for (g = 0; g < 8; g = g + 1) begin
                psum0_r[g] <= ($signed({{3{prod0_lo_r[2*g][15]}},   prod0_lo_r[2*g]})   +
                               $signed({{3{prod0_lo_r[2*g+1][15]}}, prod0_lo_r[2*g+1]})) +
                              ($signed({{6{prod0_hi_r[2*g][12]}},   prod0_hi_r[2*g]})   +
                               $signed({{6{prod0_hi_r[2*g+1][12]}}, prod0_hi_r[2*g+1]}));

                psum1_r[g] <= ($signed({{3{prod1_lo_r[2*g][15]}},   prod1_lo_r[2*g]})   +
                               $signed({{3{prod1_lo_r[2*g+1][15]}}, prod1_lo_r[2*g+1]})) +
                              ($signed({{6{prod1_hi_r[2*g][12]}},   prod1_hi_r[2*g]})   +
                               $signed({{6{prod1_hi_r[2*g+1][12]}}, prod1_hi_r[2*g+1]}));
            end
        end
    end

    // Stage 4: registered 4-to-1 partial sums per lane (breaks 8-to-1 adder tree for 150 MHz+)
    reg signed [20:0] sum0_lo4_r, sum0_hi4_r;
    reg signed [20:0] sum1_lo4_r, sum1_hi4_r;

    wire signed [20:0] sum0_lo4 = ($signed({{2{psum0_r[0][18]}}, psum0_r[0]}) +
                                   $signed({{2{psum0_r[1][18]}}, psum0_r[1]})) +
                                  ($signed({{2{psum0_r[2][18]}}, psum0_r[2]}) +
                                   $signed({{2{psum0_r[3][18]}}, psum0_r[3]}));
    wire signed [20:0] sum0_hi4 = ($signed({{2{psum0_r[4][18]}}, psum0_r[4]}) +
                                   $signed({{2{psum0_r[5][18]}}, psum0_r[5]})) +
                                  ($signed({{2{psum0_r[6][18]}}, psum0_r[6]}) +
                                   $signed({{2{psum0_r[7][18]}}, psum0_r[7]}));

    wire signed [20:0] sum1_lo4 = ($signed({{2{psum1_r[0][18]}}, psum1_r[0]}) +
                                   $signed({{2{psum1_r[1][18]}}, psum1_r[1]})) +
                                  ($signed({{2{psum1_r[2][18]}}, psum1_r[2]}) +
                                   $signed({{2{psum1_r[3][18]}}, psum1_r[3]}));
    wire signed [20:0] sum1_hi4 = ($signed({{2{psum1_r[4][18]}}, psum1_r[4]}) +
                                   $signed({{2{psum1_r[5][18]}}, psum1_r[5]})) +
                                  ($signed({{2{psum1_r[6][18]}}, psum1_r[6]}) +
                                   $signed({{2{psum1_r[7][18]}}, psum1_r[7]}));

    always @(posedge clk) begin
        if (!rst_n) begin
            sum0_lo4_r <= 21'sd0;
            sum0_hi4_r <= 21'sd0;
            sum1_lo4_r <= 21'sd0;
            sum1_hi4_r <= 21'sd0;
            sum0_o     <= 22'sd0;
            sum1_o     <= 22'sd0;
        end else begin
            sum0_lo4_r <= sum0_lo4;
            sum0_hi4_r <= sum0_hi4;
            sum1_lo4_r <= sum1_lo4;
            sum1_hi4_r <= sum1_hi4;
            sum0_o     <= $signed({sum0_lo4_r[20], sum0_lo4_r}) + $signed({sum0_hi4_r[20], sum0_hi4_r});
            sum1_o     <= $signed({sum1_lo4_r[20], sum1_lo4_r}) + $signed({sum1_hi4_r[20], sum1_hi4_r});
        end
    end

endmodule
