`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Decodes CUSTOM-0 funct3/funct7 command fields (NPU v6, 100% v5 compatible):
//   - funct3 == 0:                 Scalar test (rs1 + rs2 + funct7)
//   - funct3 != 0 && funct7 < 16:  Write arg[funct7] = {rs2, rs1}
//   - funct3 != 0 && funct7 >= 64: Dispatch op = {1'b0, funct7[4:0]} to unit funct3
//       * is_async = funct7[5] (0 = sync, 1 = async enqueue into npu_cmd_fifo)
//       * Valid units: 4 (LINEAR), 5 (VEC), 6 (ATTN), 7 (SYS)
//   - Otherwise:                   BadConfig
//////////////////////////////////////////////////////////////////////////////////

module npu_cmd_decode (
    input  wire [3:0]  funct3_i,
    input  wire [31:0] funct7_i,

    output wire        is_scalar_o,
    output wire        is_arg_wr_o,
    output wire [3:0]  arg_idx_o,
    output wire        is_run_o,
    output wire        is_async_o,
    output wire [2:0]  unit_sel_o,
    output wire [5:0]  op_o,
    output wire        is_bad_cmd_o
);

    wire [2:0] f3 = funct3_i[2:0];

    wire scalar_hit = (f3 == 3'd0);
    wire arg_hit    = (f3 != 3'd0) && (funct7_i < 32'd16);
    wire run_hit    = (f3 != 3'd0) && (funct7_i >= 32'd64);
    wire unit_valid = (f3 == 3'd4) || (f3 == 3'd5) || (f3 == 3'd6) || (f3 == 3'd7);

    assign is_scalar_o  = scalar_hit;
    assign is_arg_wr_o  = arg_hit;
    assign arg_idx_o    = funct7_i[3:0];
    assign is_run_o     = run_hit && unit_valid;
    assign is_async_o   = run_hit && unit_valid && funct7_i[5];
    assign unit_sel_o   = f3;
    assign op_o         = {1'b0, funct7_i[4:0]};
    assign is_bad_cmd_o = !scalar_hit && !arg_hit && !(run_hit && unit_valid);

endmodule
