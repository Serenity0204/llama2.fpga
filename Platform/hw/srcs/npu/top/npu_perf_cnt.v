`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// 4 x 32-bit NPU performance counters:
//   0: busy_cycles (cycles where any execution unit is active)
//   1: rd_beats    (M_AXI read data handshakes)
//   2: rd_stalls   (cycles where rd DMA is busy without transferring a beat)
//   3: wr_beats    (M_AXI write data handshakes)
//////////////////////////////////////////////////////////////////////////////////

module npu_perf_cnt (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear_i,

    input  wire        unit_busy_i,
    input  wire        rd_dma_busy_i,
    input  wire        rd_beat_i,
    input  wire        wr_beat_i,

    output reg  [31:0] cnt_busy_o,
    output reg  [31:0] cnt_rd_beats_o,
    output reg  [31:0] cnt_rd_stalls_o,
    output reg  [31:0] cnt_wr_beats_o
);

    always @(posedge clk) begin
        if (!rst_n || clear_i) begin
            cnt_busy_o      <= 32'd0;
            cnt_rd_beats_o  <= 32'd0;
            cnt_rd_stalls_o <= 32'd0;
            cnt_wr_beats_o  <= 32'd0;
        end else begin
            if (unit_busy_i) begin
                cnt_busy_o <= cnt_busy_o + 32'd1;
            end
            if (rd_beat_i) begin
                cnt_rd_beats_o <= cnt_rd_beats_o + 32'd1;
            end
            if (rd_dma_busy_i && !rd_beat_i) begin
                cnt_rd_stalls_o <= cnt_rd_stalls_o + 32'd1;
            end
            if (wr_beat_i) begin
                cnt_wr_beats_o <= cnt_wr_beats_o + 32'd1;
            end
        end
    end

endmodule
