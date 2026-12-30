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
    (* max_fanout = 16 *) reg [AW-1:0] wr_ptr;
    (* max_fanout = 16 *) reg [AW-1:0] rd_ptr;
    reg             empty_r;
    reg             full_r;

    wire do_wr = wr_en && !full_r;
    wire do_rd = rd_en && !empty_r;

    assign full    = full_r;
    assign empty   = empty_r;
    assign rd_data = mem[rd_ptr];

    always @(posedge clk) begin
        if (!rst_n || clear) begin
            wr_ptr  <= {AW{1'b0}};
            rd_ptr  <= {AW{1'b0}};
            count   <= {(AW+1){1'b0}};
            empty_r <= 1'b1;
            full_r  <= 1'b0;
        end else begin
            if (do_wr) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr      <= wr_ptr + {{(AW-1){1'b0}}, 1'b1};
            end
            if (do_rd) begin
                rd_ptr <= rd_ptr + {{(AW-1){1'b0}}, 1'b1};
            end
            case ({do_wr, do_rd})
                2'b10: begin
                    count   <= count + {{AW{1'b0}}, 1'b1};
                    empty_r <= 1'b0;
                    full_r  <= (count == (DEPTH[AW:0] - {{AW{1'b0}}, 1'b1}));
                end
                2'b01: begin
                    count   <= count - {{AW{1'b0}}, 1'b1};
                    full_r  <= 1'b0;
                    empty_r <= (count == {{AW{1'b0}}, 1'b1});
                end
                default: begin
                    count <= count;
                end
            endcase
        end
    end

endmodule
