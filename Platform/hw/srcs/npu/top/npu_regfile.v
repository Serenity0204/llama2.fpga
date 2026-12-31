`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 3 x 64-bit argument register file for NPU commands (arg0..arg2).
//////////////////////////////////////////////////////////////////////////////////

module npu_regfile (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        wr_en,
    input  wire [3:0]  wr_idx,
    input  wire [63:0] wr_data,

    output wire [63:0] arg0_o,
    output wire [63:0] arg1_o,
    output wire [63:0] arg2_o
);

    reg [63:0] regs [0:2];

    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (i = 0; i < 3; i = i + 1) begin
                regs[i] <= 64'd0;
            end
        end else if (wr_en && (wr_idx < 4'd3)) begin
            regs[wr_idx[1:0]] <= wr_data;
        end
    end

    assign arg0_o = regs[0];
    assign arg1_o = regs[1];
    assign arg2_o = regs[2];

endmodule
