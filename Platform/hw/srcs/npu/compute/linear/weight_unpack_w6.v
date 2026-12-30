`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 4-phase zero-barrel-shifter streaming unpacker for 6-bit packed weights (W6).
//
// Little-endian bitstream within each row's weight payload:
//   Weight i (0..cols-1, signed 6-bit two's complement w[5:0]) sits at bit
//   offset 6*i (chunk[6*i +: 6]).
//
// Every 3 input 128-bit beats (B0, B1, B2) unpack into 4 output 128-bit beats
// (each containing 16 sign-extended int8 weights {{2{w6[5]}}, w6[5:0]}):
//   Phase 0: consumes B0 -> emits B0[95:0],              saves rem[31:0] = B0[127:96]
//   Phase 1: consumes B1 -> emits {B1[63:0], rem[31:0]}, saves rem[63:0] = B1[127:64]
//   Phase 2: consumes B2 -> emits {B2[31:0], rem[63:0]}, saves rem[95:0] = B2[127:32]
//   Phase 3: stalls input (in_ready_o=0) -> emits rem[95:0], wraps to Phase 0
//
// When row_last_i is asserted on a firing beat (Phase 1 for cols % 64 == 32 or
// Phase 3 for cols % 64 == 0), phase resets cleanly to 0 for the next row.
// Output beat (out_valid_o, out_data_o) is registered (1-cycle pipeline).
//////////////////////////////////////////////////////////////////////////////////

module weight_unpack_w6 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clr_i,
    input  wire         en_i,
    input  wire         bp_i,
    input  wire         row_last_i,
    input  wire         in_valid_i,
    input  wire [127:0] in_data_i,
    output wire         in_ready_o,
    output wire         fire_o,
    output reg          out_valid_o,
    output reg  [127:0] out_data_o
);

    reg [1:0]  phase_r;
    reg [95:0] rem_r;

    assign in_ready_o = en_i && !bp_i && (phase_r != 2'd3);
    assign fire_o     = en_i && !bp_i && ((phase_r == 2'd3) || in_valid_i);

    reg [95:0] chunk96;
    always @(*) begin
        case (phase_r)
            2'd0:    chunk96 = in_data_i[95:0];
            2'd1:    chunk96 = {in_data_i[63:0], rem_r[31:0]};
            2'd2:    chunk96 = {in_data_i[31:0], rem_r[63:0]};
            default: chunk96 = rem_r[95:0];
        endcase
    end

    wire [127:0] unpacked;
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : gen_sext6
            wire [5:0] w6 = chunk96[6*i +: 6];
            assign unpacked[8*i +: 8] = {{2{w6[5]}}, w6};
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            phase_r     <= 2'd0;
            rem_r       <= 96'd0;
            out_valid_o <= 1'b0;
            out_data_o  <= 128'd0;
        end else begin
            out_valid_o <= 1'b0;
            if (clr_i) begin
                phase_r <= 2'd0;
            end else if (fire_o) begin
                out_valid_o <= 1'b1;
                out_data_o  <= unpacked;
                if (row_last_i) begin
                    phase_r <= 2'd0;
                end else begin
                    case (phase_r)
                        2'd0: begin
                            rem_r[31:0] <= in_data_i[127:96];
                            phase_r     <= 2'd1;
                        end
                        2'd1: begin
                            rem_r[63:0] <= in_data_i[127:64];
                            phase_r     <= 2'd2;
                        end
                        2'd2: begin
                            rem_r[95:0] <= in_data_i[127:32];
                            phase_r     <= 2'd3;
                        end
                        default: begin
                            phase_r <= 2'd0;
                        end
                    endcase
                end
            end
        end
    end

endmodule
