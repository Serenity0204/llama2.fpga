`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Compact sequential unsigned math unit for vec_unit (NPU v6 Phase 3):
//   - isqrt64(uint64_t x)              : exact 32-cycle digit-by-digit floor(sqrt(x))
//   - div64_32(uint64_t num, uint32_t) : exact 64-cycle restoring divider (q & r)
//
// Both primitives are bit-exact with FixedPoint.hpp::isqrt64 and C++ unsigned
// integer division for the entire 64-bit / 32-bit domain.
//////////////////////////////////////////////////////////////////////////////////

module vec_math (
    input  wire        clk,
    input  wire        rst_n,

    // Exact 64-bit integer square root: floor(sqrt(sqrt_x_i))
    input  wire        sqrt_start_i,
    input  wire [63:0] sqrt_x_i,
    output reg         sqrt_done_o,
    output reg  [31:0] sqrt_res_o,

    // Exact unsigned divider: div_q_o = num / den, div_r_o = num % den
    input  wire        div_start_i,
    input  wire [63:0] div_num_i,
    input  wire [31:0] div_den_i,
    output reg         div_done_o,
    output reg  [63:0] div_q_o,
    output reg  [31:0] div_r_o
);

    // ------------------------------------------------------------------------
    // isqrt64 (32 cycles)
    // ------------------------------------------------------------------------
    reg        sqrt_busy;
    reg [63:0] sqrt_rem;
    reg [63:0] sqrt_root;
    reg [63:0] sqrt_bit;

    wire [63:0] sqrt_trial = sqrt_root + sqrt_bit;
    wire [64:0] sqrt_diff  = {1'b0, sqrt_rem} - {1'b0, sqrt_trial};
    wire        sqrt_ge    = !sqrt_diff[64];
    wire [63:0] sqrt_next_root = sqrt_ge ? ((sqrt_root >> 1) + sqrt_bit) : (sqrt_root >> 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            sqrt_busy   <= 1'b0;
            sqrt_rem    <= 64'd0;
            sqrt_root   <= 64'd0;
            sqrt_bit    <= 64'd0;
            sqrt_done_o <= 1'b0;
            sqrt_res_o  <= 32'd0;
        end else begin
            sqrt_done_o <= 1'b0;
            if (sqrt_start_i) begin
                sqrt_busy <= 1'b1;
                sqrt_rem  <= sqrt_x_i;
                sqrt_root <= 64'd0;
                sqrt_bit  <= 64'h4000_0000_0000_0000;
            end else if (sqrt_busy) begin
                if (sqrt_ge) begin
                    sqrt_rem <= sqrt_diff[63:0];
                end
                sqrt_root <= sqrt_next_root;
                if (sqrt_bit == 64'd1) begin
                    sqrt_busy   <= 1'b0;
                    sqrt_done_o <= 1'b1;
                    sqrt_res_o  <= sqrt_next_root[31:0];
                end else begin
                    sqrt_bit <= sqrt_bit >> 2;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // div64_32 restoring divider (64 cycles)
    // ------------------------------------------------------------------------
    reg        div_busy;
    reg [6:0]  div_cnt;
    reg [32:0] div_rem;
    reg [63:0] div_quot;
    reg [31:0] div_den_r;

    wire [32:0] div_shifted = {div_rem[31:0], div_quot[63]};
    wire [32:0] div_sub     = div_shifted - {1'b0, div_den_r};
    wire        div_ge      = !div_sub[32];
    wire [32:0] div_next_r  = div_ge ? div_sub : div_shifted;
    wire [63:0] div_next_q  = {div_quot[62:0], div_ge};

    always @(posedge clk) begin
        if (!rst_n) begin
            div_busy   <= 1'b0;
            div_cnt    <= 7'd0;
            div_rem    <= 33'd0;
            div_quot   <= 64'd0;
            div_den_r  <= 32'd0;
            div_done_o <= 1'b0;
            div_q_o    <= 64'd0;
            div_r_o    <= 32'd0;
        end else begin
            div_done_o <= 1'b0;
            if (div_start_i) begin
                if (div_den_i == 32'd0) begin
                    div_done_o <= 1'b1;
                    div_q_o    <= 64'd0;
                    div_r_o    <= 32'd0;
                end else begin
                    div_busy  <= 1'b1;
                    div_cnt   <= 7'd64;
                    div_rem   <= 33'd0;
                    div_quot  <= div_num_i;
                    div_den_r <= div_den_i;
                end
            end else if (div_busy) begin
                div_rem  <= div_next_r;
                div_quot <= div_next_q;
                if (div_cnt == 7'd1) begin
                    div_busy   <= 1'b0;
                    div_done_o <= 1'b1;
                    div_q_o    <= div_next_q;
                    div_r_o    <= div_next_r[31:0];
                end else begin
                    div_cnt <= div_cnt - 7'd1;
                end
            end
        end
    end

endmodule
