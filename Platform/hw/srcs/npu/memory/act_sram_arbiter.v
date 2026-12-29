`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Muxes act_sram read/write ports across active NPU unit (sys, linear, vec, attn).
// Only one unit is active at a time.
//////////////////////////////////////////////////////////////////////////////////

module act_sram_arbiter #(
    parameter integer AW = 12
) (
    input  wire [2:0]      active_unit,

    // sys_unit (funct3 == 7)
    input  wire            sys_wr_en,
    input  wire [AW-1:0]   sys_wr_addr,
    input  wire [127:0]    sys_wr_data,
    input  wire [15:0]     sys_wr_strb,
    input  wire            sys_rd_en,
    input  wire [AW-1:0]   sys_rd_addr,

    // linear_unit (funct3 == 4)
    input  wire            lin_wr_en,
    input  wire [AW-1:0]   lin_wr_addr,
    input  wire [127:0]    lin_wr_data,
    input  wire [15:0]     lin_wr_strb,
    input  wire            lin_rd_en,
    input  wire [AW-1:0]   lin_rd_addr,

    // vec_unit (funct3 == 5)
    input  wire            vec_wr_en,
    input  wire [AW-1:0]   vec_wr_addr,
    input  wire [127:0]    vec_wr_data,
    input  wire [15:0]     vec_wr_strb,
    input  wire            vec_rd_en,
    input  wire [AW-1:0]   vec_rd_addr,

    // attn_unit (funct3 == 6)
    input  wire            attn_wr_en,
    input  wire [AW-1:0]   attn_wr_addr,
    input  wire [127:0]    attn_wr_data,
    input  wire [15:0]     attn_wr_strb,
    input  wire            attn_rd_en,
    input  wire [AW-1:0]   attn_rd_addr,

    // To act_sram
    output reg             sram_wr_en,
    output reg  [AW-1:0]   sram_wr_addr,
    output reg  [127:0]    sram_wr_data,
    output reg  [15:0]     sram_wr_strb,
    output reg             sram_rd_en,
    output reg  [AW-1:0]   sram_rd_addr
);

    localparam [2:0] UNIT_LINEAR = 3'd4;
    localparam [2:0] UNIT_VEC    = 3'd5;
    localparam [2:0] UNIT_ATTN   = 3'd6;
    localparam [2:0] UNIT_SYS    = 3'd7;

    always @(*) begin
        sram_wr_en   = 1'b0;
        sram_wr_addr = {AW{1'b0}};
        sram_wr_data = 128'd0;
        sram_wr_strb = 16'd0;
        sram_rd_en   = 1'b0;
        sram_rd_addr = {AW{1'b0}};

        case (active_unit)
            UNIT_SYS: begin
                sram_wr_en   = sys_wr_en;
                sram_wr_addr = sys_wr_addr;
                sram_wr_data = sys_wr_data;
                sram_wr_strb = sys_wr_strb;
                sram_rd_en   = sys_rd_en;
                sram_rd_addr = sys_rd_addr;
            end
            UNIT_LINEAR: begin
                sram_wr_en   = lin_wr_en;
                sram_wr_addr = lin_wr_addr;
                sram_wr_data = lin_wr_data;
                sram_wr_strb = lin_wr_strb;
                sram_rd_en   = lin_rd_en;
                sram_rd_addr = lin_rd_addr;
            end
            UNIT_VEC: begin
                sram_wr_en   = vec_wr_en;
                sram_wr_addr = vec_wr_addr;
                sram_wr_data = vec_wr_data;
                sram_wr_strb = vec_wr_strb;
                sram_rd_en   = vec_rd_en;
                sram_rd_addr = vec_rd_addr;
            end
            UNIT_ATTN: begin
                sram_wr_en   = attn_wr_en;
                sram_wr_addr = attn_wr_addr;
                sram_wr_data = attn_wr_data;
                sram_wr_strb = attn_wr_strb;
                sram_rd_en   = attn_rd_en;
                sram_rd_addr = attn_rd_addr;
            end
            default: begin
                sram_wr_en = 1'b0;
                sram_rd_en = 1'b0;
            end
        endcase
    end

endmodule
