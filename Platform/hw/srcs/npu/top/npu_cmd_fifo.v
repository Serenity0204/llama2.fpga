`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Depth-16 synchronous command FIFO for non-blocking async NPU execution.
//
// Each entry snapshots the full command context at enqueue time so subsequent
// CPU writes to npu_regfile (arg0..arg3) never corrupt queued commands:
//   {unit_sel[2:0], op[4:0], rs1[31:0], rs2[31:0], arg0[63:0], arg1[63:0], arg2[63:0], arg3[63:0]}
//   Total width = 328 bits.
//////////////////////////////////////////////////////////////////////////////////

module npu_cmd_fifo #(
    parameter integer DEPTH = 16
) (
    input  wire        clk,
    input  wire        rst_n,

    // Enqueue port
    input  wire        wr_en_i,
    input  wire [2:0]  wr_unit_i,
    input  wire [4:0]  wr_op_i,
    input  wire [31:0] wr_rs1_i,
    input  wire [31:0] wr_rs2_i,
    input  wire [63:0] wr_arg0_i,
    input  wire [63:0] wr_arg1_i,
    input  wire [63:0] wr_arg2_i,
    input  wire [63:0] wr_arg3_i,
    output wire        full_o,

    // Dequeue port (FWFT)
    input  wire        rd_en_i,
    output wire [2:0]  rd_unit_o,
    output wire [4:0]  rd_op_o,
    output wire [31:0] rd_rs1_o,
    output wire [31:0] rd_rs2_o,
    output wire [63:0] rd_arg0_o,
    output wire [63:0] rd_arg1_o,
    output wire [63:0] rd_arg2_o,
    output wire [63:0] rd_arg3_o,
    output wire        empty_o,

    output wire [$clog2(DEPTH):0] count_o
);

    localparam integer ENTRY_W = 3 + 5 + 32 + 32 + 64 + 64 + 64 + 64; // 328 bits

    wire [ENTRY_W-1:0] wr_pack = {
        wr_unit_i,
        wr_op_i,
        wr_rs1_i,
        wr_rs2_i,
        wr_arg0_i,
        wr_arg1_i,
        wr_arg2_i,
        wr_arg3_i
    };

    wire [ENTRY_W-1:0] rd_pack;

    sync_fifo #(
        .WIDTH(ENTRY_W),
        .DEPTH(DEPTH)
    ) u_fifo (
        .clk    (clk),
        .rst_n  (rst_n),
        .clear  (1'b0),
        .wr_en  (wr_en_i),
        .wr_data(wr_pack),
        .full   (full_o),
        .rd_en  (rd_en_i),
        .rd_data(rd_pack),
        .empty  (empty_o),
        .count  (count_o)
    );

    assign rd_arg3_o = rd_pack[63:0];
    assign rd_arg2_o = rd_pack[127:64];
    assign rd_arg1_o = rd_pack[191:128];
    assign rd_arg0_o = rd_pack[255:192];
    assign rd_rs2_o  = rd_pack[287:256];
    assign rd_rs1_o  = rd_pack[319:288];
    assign rd_op_o   = rd_pack[324:320];
    assign rd_unit_o = rd_pack[327:325];

endmodule
