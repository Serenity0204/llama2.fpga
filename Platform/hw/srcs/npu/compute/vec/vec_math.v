`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Compact sequential unsigned math unit for vec_unit (NPU v7, 150 MHz+):
//   - isqrt64(uint64_t x)              : exact 64-cycle (2 cyc/bit) floor(sqrt(x))
//   - div64_32(uint64_t num, uint32_t) : exact 128-cycle (2 cyc/bit) restoring divider
//
// Each bit iteration is split into CALC (trial subtract/compare registered) and
// UPD (update rem/root/quot) to eliminate the 64-bit carry-chain critical path.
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
    // isqrt64 (2 cycles/bit = 64 cycles total)
    // Invariant: sqrt_root and sqrt_bit never overlap, so root + bit == root | bit.
    // Stage 1 (SQ_CALC): register 65-bit trial difference (single carry chain)
    // Stage 2 (SQ_UPD):  commit rem / root / bit based on sign of sqrt_diff_r
    // ------------------------------------------------------------------------
    localparam [1:0] SQ_IDLE = 2'd0;
    localparam [1:0] SQ_CALC = 2'd1;
    localparam [1:0] SQ_UPD  = 2'd2;

    reg [1:0]  sqrt_state;
    reg [63:0] sqrt_rem;
    reg [63:0] sqrt_root;
    reg [63:0] sqrt_bit;
    reg [64:0] sqrt_diff_r;

    wire [63:0] sqrt_trial     = sqrt_root | sqrt_bit;
    wire [64:0] sqrt_diff_c    = {1'b0, sqrt_rem} - {1'b0, sqrt_trial};
    wire        sqrt_ge        = !sqrt_diff_r[64];
    wire [63:0] sqrt_next_root = sqrt_ge ? ((sqrt_root >> 1) | sqrt_bit) : (sqrt_root >> 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            sqrt_state  <= SQ_IDLE;
            sqrt_rem    <= 64'd0;
            sqrt_root   <= 64'd0;
            sqrt_bit    <= 64'd0;
            sqrt_diff_r <= 65'd0;
            sqrt_done_o <= 1'b0;
            sqrt_res_o  <= 32'd0;
        end else begin
            sqrt_done_o <= 1'b0;
            if (sqrt_start_i) begin
                sqrt_state <= SQ_CALC;
                sqrt_rem   <= sqrt_x_i;
                sqrt_root  <= 64'd0;
                sqrt_bit   <= 64'h4000_0000_0000_0000;
            end else begin
                case (sqrt_state)
                    SQ_CALC: begin
                        sqrt_diff_r <= sqrt_diff_c;
                        sqrt_state  <= SQ_UPD;
                    end

                    SQ_UPD: begin
                        if (sqrt_ge) begin
                            sqrt_rem <= sqrt_diff_r[63:0];
                        end
                        sqrt_root <= sqrt_next_root;
                        if (sqrt_bit == 64'd1) begin
                            sqrt_state  <= SQ_IDLE;
                            sqrt_done_o <= 1'b1;
                            sqrt_res_o  <= sqrt_next_root[31:0];
                        end else begin
                            sqrt_bit   <= sqrt_bit >> 2;
                            sqrt_state <= SQ_CALC;
                        end
                    end

                    default: sqrt_state <= SQ_IDLE;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------------
    // div64_32 restoring divider (2 cycles/bit = 128 cycles total)
    // Stage 1 (DIV_CALC): register shifted remainder & trial subtract
    // Stage 2 (DIV_UPD):  commit rem / quot / cnt
    // ------------------------------------------------------------------------
    localparam [1:0] DIV_IDLE = 2'd0;
    localparam [1:0] DIV_CALC = 2'd1;
    localparam [1:0] DIV_UPD  = 2'd2;

    reg [1:0]  div_state;
    reg [6:0]  div_cnt;
    reg [32:0] div_rem;
    reg [63:0] div_quot;
    reg [31:0] div_den_r;
    reg [32:0] div_shifted_r;
    reg [32:0] div_sub_r;

    wire [32:0] div_shifted = {div_rem[31:0], div_quot[63]};
    wire [32:0] div_sub     = div_shifted - {1'b0, div_den_r};
    wire        div_ge      = !div_sub_r[32];
    wire [32:0] div_next_r  = div_ge ? div_sub_r : div_shifted_r;
    wire [63:0] div_next_q  = {div_quot[62:0], div_ge};

    always @(posedge clk) begin
        if (!rst_n) begin
            div_state     <= DIV_IDLE;
            div_cnt       <= 7'd0;
            div_rem       <= 33'd0;
            div_quot      <= 64'd0;
            div_den_r     <= 32'd0;
            div_shifted_r <= 33'd0;
            div_sub_r     <= 33'd0;
            div_done_o    <= 1'b0;
            div_q_o       <= 64'd0;
            div_r_o       <= 32'd0;
        end else begin
            div_done_o <= 1'b0;
            if (div_start_i) begin
                if (div_den_i == 32'd0) begin
                    div_state  <= DIV_IDLE;
                    div_done_o <= 1'b1;
                    div_q_o    <= 64'd0;
                    div_r_o    <= 32'd0;
                end else begin
                    div_state <= DIV_CALC;
                    div_cnt   <= 7'd64;
                    div_rem   <= 33'd0;
                    div_quot  <= div_num_i;
                    div_den_r <= div_den_i;
                end
            end else begin
                case (div_state)
                    DIV_CALC: begin
                        div_shifted_r <= div_shifted;
                        div_sub_r     <= div_sub;
                        div_state     <= DIV_UPD;
                    end

                    DIV_UPD: begin
                        div_rem  <= div_next_r;
                        div_quot <= div_next_q;
                        if (div_cnt == 7'd1) begin
                            div_state  <= DIV_IDLE;
                            div_done_o <= 1'b1;
                            div_q_o    <= div_next_q;
                            div_r_o    <= div_next_r[31:0];
                        end else begin
                            div_cnt   <= div_cnt - 7'd1;
                            div_state <= DIV_CALC;
                        end
                    end

                    default: div_state <= DIV_IDLE;
                endcase
            end
        end
    end

endmodule
