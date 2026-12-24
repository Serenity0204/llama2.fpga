`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Parameterized synchronous FWFT FIFO.
//
// DEPTH must be a power of 2 (>= 2). Uses distributed RAM / registers for
// shallow queues with zero-latency first-word fall-through reads.
//////////////////////////////////////////////////////////////////////////////////

module sync_fifo #(
    parameter integer WIDTH = 128,
    parameter integer DEPTH = 16
) (
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  clear,

    input  wire                  wr_en,
    input  wire [WIDTH-1:0]      wr_data,
    output wire                  full,

    input  wire                  rd_en,
    output wire [WIDTH-1:0]      rd_data,
    output wire                  empty,

    output reg  [$clog2(DEPTH):0] count
);

    localparam integer AW = $clog2(DEPTH);

    reg [WIDTH-1:0] mem [0:DEPTH-1];
    reg [AW-1:0]    wr_ptr;
    reg [AW-1:0]    rd_ptr;

    wire do_wr = wr_en && !full;
    wire do_rd = rd_en && !empty;

    assign full    = (count == DEPTH[AW:0]);
    assign empty   = (count == {AW+1{1'b0}});
    assign rd_data = mem[rd_ptr];

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            wr_ptr <= {AW{1'b0}};
            rd_ptr <= {AW{1'b0}};
            count  <= {(AW+1){1'b0}};
        end else begin
            if (do_wr) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr      <= wr_ptr + {{(AW-1){1'b0}}, 1'b1};
            end
            if (do_rd) begin
                rd_ptr <= rd_ptr + {{(AW-1){1'b0}}, 1'b1};
            end
            case ({do_wr, do_rd})
                2'b10:   count <= count + {{AW{1'b0}}, 1'b1};
                2'b01:   count <= count - {{AW{1'b0}}, 1'b1};
                default: count <= count;
            endcase
        end
    end

endmodule
