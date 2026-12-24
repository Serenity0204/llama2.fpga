`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Pipelined 16x int8 / 32x int4 dot-product beat datapath.
//
// Latency: 3 cycles (registered multiply -> 8-way partial sums -> final sum).
// Throughput: 1 beat per cycle.
//
// Packing (matches Platform/sw/model/ModelWeights.hpp & CPUGemv.cpp):
//   - int8 (is_int4=0): 16 signed int8 weights in w_beat[8*i +: 8] multiplied
//     by 16 signed int8 activations in x_beat0[8*i +: 8].
//   - int4 (is_int4=1): 16 packed bytes in w_beat[8*b +: 8]:
//       even index (2*b)   = low nibble  signed int4 -> x[2*b]
//       odd  index (2*b+1) = high nibble signed int4 -> x[2*b+1]
//     where x[0..15] = x_beat0 and x[16..31] = x_beat1.
//////////////////////////////////////////////////////////////////////////////////

module mac_lanes (
    input  wire                clk,
    input  wire                rst_n,

    input  wire                valid_i,
    input  wire                is_int4_i,
    input  wire [127:0]        w_beat_i,
    input  wire [127:0]        x_beat0_i,
    input  wire [127:0]        x_beat1_i,

    output reg                 valid_o,
    output reg  signed [21:0]  sum_o
);

    wire [255:0] x_pair = {x_beat1_i, x_beat0_i};

    // Stage 1: 16 lo/int8 products (signed 16-bit) + 16 hi int4 products (signed 13-bit)
    reg signed [15:0] p_lo_r [0:15];
    reg signed [12:0] p_hi_r [0:15];
    reg               v_s1;

    integer b;
    reg signed [7:0]  w_lo_s;
    reg signed [3:0]  w_hi_s;
    reg signed [7:0]  x_lo_s;
    reg signed [7:0]  x_hi_s;
    reg signed [15:0] mult_lo;
    reg signed [12:0] mult_hi;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s1 <= 1'b0;
            for (b = 0; b < 16; b = b + 1) begin
                p_lo_r[b] <= 16'sd0;
                p_hi_r[b] <= 13'sd0;
            end
        end else begin
            v_s1 <= valid_i;
            if (valid_i) begin
                for (b = 0; b < 16; b = b + 1) begin
                    if (is_int4_i) begin
                        w_lo_s  = {{4{w_beat_i[8*b + 3]}}, w_beat_i[8*b +: 4]};
                        w_hi_s  = w_beat_i[8*b + 4 +: 4];
                        x_lo_s  = x_pair[8*(2*b) +: 8];
                        x_hi_s  = x_pair[8*(2*b + 1) +: 8];
                        mult_lo = w_lo_s * x_lo_s;
                        mult_hi = w_hi_s * x_hi_s;
                    end else begin
                        w_lo_s  = w_beat_i[8*b +: 8];
                        w_hi_s  = 4'sd0;
                        x_lo_s  = x_beat0_i[8*b +: 8];
                        x_hi_s  = 8'sd0;
                        mult_lo = w_lo_s * x_lo_s;
                        mult_hi = 13'sd0;
                    end
                    p_lo_r[b] <= mult_lo;
                    p_hi_r[b] <= mult_hi;
                end
            end
        end
    end

    // Stage 2: sum pairs into 8 partial sums (signed 19-bit)
    reg signed [18:0] psum_r [0:7];
    reg               v_s2;

    integer g;
    always @(posedge clk) begin
        if (!rst_n) begin
            v_s2 <= 1'b0;
            for (g = 0; g < 8; g = g + 1) begin
                psum_r[g] <= 19'sd0;
            end
        end else begin
            v_s2 <= v_s1;
            if (v_s1) begin
                for (g = 0; g < 8; g = g + 1) begin
                    psum_r[g] <= ($signed({{3{p_lo_r[2*g][15]}},     p_lo_r[2*g]}) +
                                  $signed({{3{p_lo_r[2*g+1][15]}},   p_lo_r[2*g+1]})) +
                                 ($signed({{6{p_hi_r[2*g][12]}},     p_hi_r[2*g]}) +
                                  $signed({{6{p_hi_r[2*g+1][12]}},   p_hi_r[2*g+1]}));
                end
            end
        end
    end

    // Stage 3: balanced 8-to-1 reduction (signed 22-bit)
    wire signed [20:0] sum_lo4 = ($signed({{2{psum_r[0][18]}}, psum_r[0]}) +
                                  $signed({{2{psum_r[1][18]}}, psum_r[1]})) +
                                 ($signed({{2{psum_r[2][18]}}, psum_r[2]}) +
                                  $signed({{2{psum_r[3][18]}}, psum_r[3]}));

    wire signed [20:0] sum_hi4 = ($signed({{2{psum_r[4][18]}}, psum_r[4]}) +
                                  $signed({{2{psum_r[5][18]}}, psum_r[5]})) +
                                 ($signed({{2{psum_r[6][18]}}, psum_r[6]}) +
                                  $signed({{2{psum_r[7][18]}}, psum_r[7]}));

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            sum_o   <= 22'sd0;
        end else begin
            valid_o <= v_s2;
            if (v_s2) begin
                sum_o <= $signed({sum_lo4[20], sum_lo4}) + $signed({sum_hi4[20], sum_hi4});
            end
        end
    end

endmodule
