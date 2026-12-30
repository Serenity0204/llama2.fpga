`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 128 KiB (8192 x 128-bit) simple dual-port activation SRAM with 16-bit byte enables.
//
// Inferred as Block RAM (32 x RAMB36E1 on Artix-7). Read latency is 1 cycle.
//////////////////////////////////////////////////////////////////////////////////

module act_sram #(
    parameter integer AW = 13
) (
    input  wire            clk,

    // Write port (byte-enabled)
    input  wire            wr_en,
    input  wire [AW-1:0]   wr_addr,
    input  wire [127:0]    wr_data,
    input  wire [15:0]     wr_strb,

    // Read port (1-cycle synchronous latency)
    input  wire            rd_en,
    input  wire [AW-1:0]   rd_addr,
    output reg  [127:0]    rd_data
);

    localparam integer DEPTH = (1 << AW);

    (* ram_style = "block" *) reg [127:0] mem [0:DEPTH-1];

    integer i;
    always @(posedge clk) begin
        if (wr_en) begin
            for (i = 0; i < 16; i = i + 1) begin
                if (wr_strb[i]) begin
                    mem[wr_addr][8*i +: 8] <= wr_data[8*i +: 8];
                end
            end
        end
        if (rd_en) begin
            rd_data <= mem[rd_addr];
        end
    end

endmodule
