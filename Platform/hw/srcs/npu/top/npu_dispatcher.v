`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Tracks active execution unit, issues 1-cycle start pulses, and muxes
// completion handshake (NPU_done, NPU_out).
//
// Immediate commands (scalar add, arg write, bad cmd) complete in 1 cycle
// directly from registered outputs. Multi-cycle units drive their own
// registered done/result pulses which are muxed cleanly onto NPU_done/NPU_out.
//////////////////////////////////////////////////////////////////////////////////

module npu_dispatcher (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        npu_start_i,
    input  wire [31:0] rs1_i,
    input  wire [31:0] rs2_i,
    input  wire [31:0] funct7_i,

    input  wire        is_scalar_i,
    input  wire        is_arg_wr_i,
    input  wire        is_run_i,
    input  wire [2:0]  unit_sel_i,
    input  wire [5:0]  op_i,
    input  wire        is_bad_cmd_i,

    // Unit start pulses + latched command payload
    output reg         sys_start_o,
    output reg         lin_start_o,
    output reg         attn_start_o,
    output reg  [5:0]  cmd_op_o,
    output reg  [31:0] cmd_rs1_o,
    output reg  [31:0] cmd_rs2_o,

    // Unit completion interfaces (registered inside units)
    input  wire        sys_done_i,
    input  wire [31:0] sys_result_i,
    input  wire        lin_done_i,
    input  wire [31:0] lin_result_i,
    input  wire        attn_done_i,
    input  wire [31:0] attn_result_i,

    // Status & arbiter select
    output wire [2:0]  active_unit_o,
    output wire        busy_o,

    // CPU response
    output wire        npu_done_o,
    output wire [31:0] npu_out_o
);

    localparam [2:0] UNIT_NONE   = 3'd0;
    localparam [2:0] UNIT_LINEAR = 3'd4;
    localparam [2:0] UNIT_ATTN   = 3'd6;
    localparam [2:0] UNIT_SYS    = 3'd7;

    reg [2:0]  active_unit_r;
    reg        imm_done_r;
    reg [31:0] imm_out_r;

    reg        unit_done_mux;
    reg [31:0] unit_out_mux;

    always @(*) begin
        unit_done_mux = 1'b0;
        unit_out_mux  = 32'd0;
        case (active_unit_r)
            UNIT_SYS: begin
                unit_done_mux = sys_done_i;
                unit_out_mux  = sys_result_i;
            end
            UNIT_LINEAR: begin
                unit_done_mux = lin_done_i;
                unit_out_mux  = lin_result_i;
            end
            UNIT_ATTN: begin
                unit_done_mux = attn_done_i;
                unit_out_mux  = attn_result_i;
            end
            default: begin
                unit_done_mux = 1'b0;
                unit_out_mux  = 32'd0;
            end
        endcase
    end

    assign active_unit_o = active_unit_r;
    assign busy_o        = (active_unit_r != UNIT_NONE);
    assign npu_done_o    = imm_done_r || unit_done_mux;
    assign npu_out_o     = imm_done_r ? imm_out_r : unit_out_mux;

    always @(posedge clk) begin
        if (!rst_n) begin
            active_unit_r <= UNIT_NONE;
            imm_done_r    <= 1'b0;
            imm_out_r     <= 32'd0;
            sys_start_o   <= 1'b0;
            lin_start_o   <= 1'b0;
            attn_start_o  <= 1'b0;
            cmd_op_o      <= 6'd0;
            cmd_rs1_o     <= 32'd0;
            cmd_rs2_o     <= 32'd0;
        end else begin
            imm_done_r   <= 1'b0;
            sys_start_o  <= 1'b0;
            lin_start_o  <= 1'b0;
            attn_start_o <= 1'b0;

            if (unit_done_mux) begin
                active_unit_r <= UNIT_NONE;
            end else if (npu_start_i && !busy_o) begin
                if (is_scalar_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= rs1_i + rs2_i + funct7_i;
                end else if (is_arg_wr_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= 32'd0;
                end else if (is_bad_cmd_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= {2'd1, 30'd0};
                end else if (is_run_i) begin
                    active_unit_r <= unit_sel_i;
                    cmd_op_o      <= op_i;
                    cmd_rs1_o     <= rs1_i;
                    cmd_rs2_o     <= rs2_i;
                    case (unit_sel_i)
                        UNIT_SYS:    sys_start_o  <= 1'b1;
                        UNIT_LINEAR: lin_start_o  <= 1'b1;
                        UNIT_ATTN:   attn_start_o <= 1'b1;
                        default: begin
                            active_unit_r <= UNIT_NONE;
                            imm_done_r    <= 1'b1;
                            imm_out_r     <= {2'd1, 30'd0};
                        end
                    endcase
                end
            end
        end
    end

endmodule
