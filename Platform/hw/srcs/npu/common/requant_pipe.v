`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Pipelined fixed-point requantizer, bit-exact with FixedPoint.hpp:
//
//   out = int32((int64(x) * int64(m) + (int64(1) << (s - 1))) >> s)
//
// Uses 16x16 signed/unsigned partial-product decomposition for clean DSP48E1
// inference and short critical paths at 81.25 MHz (12.308 ns).
//
// Latency: 5 cycles, throughput: 1 result per cycle.
//////////////////////////////////////////////////////////////////////////////////

module requant_pipe #(
    parameter integer META_W = 1
) (
    input  wire                   clk,
    input  wire                   rst_n,

    input  wire                   valid_i,
    input  wire signed [31:0]     x_i,
    input  wire signed [31:0]     m_i,
    input  wire        [31:0]     s_i,
    input  wire [META_W-1:0]      meta_i,

    output reg                    valid_o,
    output reg  signed [31:0]     out_o,
    output reg  [META_W-1:0]      meta_o
);

    // Stage 0: input register stage breaks cross-module mux -> DSP A/B critical path
    reg               v_s0;
    reg [META_W-1:0]  meta_s0;
    reg [5:0]         s_s0;
    reg signed [31:0] x_s0;
    reg signed [31:0] m_s0;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s0    <= 1'b0;
            meta_s0 <= {META_W{1'b0}};
            s_s0    <= 6'd0;
            x_s0    <= 32'sd0;
            m_s0    <= 32'sd0;
        end else begin
            v_s0    <= valid_i;
            meta_s0 <= meta_i;
            s_s0    <= s_i[5:0];
            x_s0    <= x_i;
            m_s0    <= m_i;
        end
    end

    // Stage 1: 4 x (16/17-bit) partial products (DSP48E1 friendly)
    wire signed [15:0] x_hi = x_s0[31:16];
    wire signed [16:0] x_lo = {1'b0, x_s0[15:0]};
    wire signed [15:0] m_hi = m_s0[31:16];
    wire signed [16:0] m_lo = {1'b0, m_s0[15:0]};

    reg               v_s1;
    reg [META_W-1:0]  meta_s1;
    reg [5:0]         s_s1;
    reg signed [31:0] p_hh_s1;
    reg signed [32:0] p_hl_s1;
    reg signed [32:0] p_lh_s1;
    reg        [31:0] p_ll_s1;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s1    <= 1'b0;
            meta_s1 <= {META_W{1'b0}};
            s_s1    <= 6'd0;
            p_hh_s1 <= 32'sd0;
            p_hl_s1 <= 33'sd0;
            p_lh_s1 <= 33'sd0;
            p_ll_s1 <= 32'd0;
        end else begin
            v_s1    <= v_s0;
            meta_s1 <= meta_s0;
            s_s1    <= s_s0;
            p_hh_s1 <= x_hi * m_hi;
            p_hl_s1 <= x_hi * m_lo;
            p_lh_s1 <= x_lo * m_hi;
            p_ll_s1 <= x_s0[15:0] * m_s0[15:0];
        end
    end

    // Stage 2: combine mid partial products, prepare rounding offset
    reg               v_s2;
    reg [META_W-1:0]  meta_s2;
    reg [5:0]         s_s2;
    reg signed [63:0] prod_hl_s2;
    reg signed [33:0] mid_s2;
    reg signed [63:0] round_s2;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s2       <= 1'b0;
            meta_s2    <= {META_W{1'b0}};
            s_s2       <= 6'd0;
            prod_hl_s2 <= 64'sd0;
            mid_s2     <= 34'sd0;
            round_s2   <= 64'sd0;
        end else begin
            v_s2       <= v_s1;
            meta_s2    <= meta_s1;
            s_s2       <= s_s1;
            // Exact identity: p_hh * 2^32 + p_ll == {p_hh, p_ll} because p_ll >= 0
            prod_hl_s2 <= $signed({p_hh_s1, p_ll_s1});
            mid_s2     <= $signed({p_hl_s1[32], p_hl_s1}) + $signed({p_lh_s1[32], p_lh_s1});
            if (s_s1 == 6'd0) begin
                round_s2 <= 64'sd0;
            end else begin
                round_s2 <= 64'sd1 << (s_s1 - 6'd1);
            end
        end
    end

    // Stage 3a: combine prod_hl_s2 + mid_ext (2-input 64-bit add)
    reg               v_s3a;
    reg [META_W-1:0]  meta_s3a;
    reg [5:0]         s_s3a;
    reg signed [63:0] prod64_s3a;
    reg signed [63:0] round_s3a;

    wire signed [63:0] mid_ext = {{14{mid_s2[33]}}, mid_s2, 16'd0};

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s3a      <= 1'b0;
            meta_s3a   <= {META_W{1'b0}};
            s_s3a      <= 6'd0;
            prod64_s3a <= 64'sd0;
            round_s3a  <= 64'sd0;
        end else begin
            v_s3a      <= v_s2;
            meta_s3a   <= meta_s2;
            s_s3a      <= s_s2;
            prod64_s3a <= prod_hl_s2 + mid_ext;
            round_s3a  <= round_s2;
        end
    end

    // Stage 3b: rounding addition (2-input 64-bit add)
    reg               v_s3;
    reg [META_W-1:0]  meta_s3;
    reg [5:0]         s_s3;
    reg signed [63:0] rounded_s3;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s3       <= 1'b0;
            meta_s3    <= {META_W{1'b0}};
            s_s3       <= 6'd0;
            rounded_s3 <= 64'sd0;
        end else begin
            v_s3       <= v_s3a;
            meta_s3    <= meta_s3a;
            s_s3       <= s_s3a;
            rounded_s3 <= prod64_s3a + round_s3a;
        end
    end

    // Stage 4: coarse arithmetic right shift (by 0, 16, 32, 48)
    reg               v_s4;
    reg [META_W-1:0]  meta_s4;
    reg [3:0]         s_fine_s4;
    reg signed [47:0] shift_c_s4;

    always @(posedge clk) begin
        if (!rst_n) begin
            v_s4       <= 1'b0;
            meta_s4    <= {META_W{1'b0}};
            s_fine_s4  <= 4'd0;
            shift_c_s4 <= 48'sd0;
        end else begin
            v_s4      <= v_s3;
            meta_s4   <= meta_s3;
            s_fine_s4 <= s_s3[3:0];
            case (s_s3[5:4])
                2'd0: shift_c_s4 <= rounded_s3[47:0];
                2'd1: shift_c_s4 <= rounded_s3[63:16];
                2'd2: shift_c_s4 <= {{16{rounded_s3[63]}}, rounded_s3[63:32]};
                2'd3: shift_c_s4 <= {{32{rounded_s3[63]}}, rounded_s3[63:48]};
            endcase
        end
    end

    // Stage 5: fine arithmetic right shift (by 0..15) -> truncate to signed 32-bit
    wire signed [47:0] shifted_final = shift_c_s4 >>> s_fine_s4;

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_o <= 1'b0;
            out_o   <= 32'sd0;
            meta_o  <= {META_W{1'b0}};
        end else begin
            valid_o <= v_s4;
            meta_o  <= meta_s4;
            if (v_s4) begin
                out_o <= shifted_final[31:0];
            end
        end
    end

endmodule
