`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Non-blocking command ingress, async FIFO drain, and unit dispatcher (NPU v6).
//
// CPU Handshake Safety (works for BOTH 1-cycle pulse & multi-cycle held NPU_start):
//   - If an async enqueue sees fifo_full==1 or a sync command sees the queue/unit
//     busy, it latches the full command + arg0..arg2 snapshot internally until
//     it can proceed — safe even when the TinyRISC-V CPU pulses NPU_start for
//     only 1 cycle (Backend_top.v npu_start_r).
//   - Never double-accepts a held NPU_start pulse.
//   - Accepts back-to-back NPU_start immediately on the cycle after NPU_done.
//
// Execution Semantics:
//   - Scalar (f3 == 0), arg write (f7 < 16), bad cmd: 1-cycle immediate even
//     while an async command is executing (queued cmds snapshot arg0..arg2).
//   - Async enqueue (is_async_i == 1): pushes snapshot into npu_cmd_fifo and
//     pulses NPU_done=1 with NPU_out=0 in 1 cycle. Stalls only if FIFO is full.
//   - SYS_WAIT (unit=7, op=5, sync): stalls until fifo_empty && !unit_busy,
//     returns {sticky_err[1:0], last_async_val[29:0]} and clears sticky_err.
//   - Other sync commands: stalls until fifo_empty && !unit_busy, then runs
//     directly on the target unit with snapshotted arg0..arg2, pulsing NPU_done
//     with that command's exact result upon completion.
//////////////////////////////////////////////////////////////////////////////////

module npu_dispatcher (
    input  wire        clk,
    input  wire        rst_n,

    // CPU CUSTOM-0 ingress
    input  wire        npu_start_i,
    input  wire [31:0] rs1_i,
    input  wire [31:0] rs2_i,
    input  wire [31:0] funct7_i,

    input  wire        is_scalar_i,
    input  wire        is_arg_wr_i,
    input  wire        is_run_i,
    input  wire        is_async_i,
    input  wire [2:0]  unit_sel_i,
    input  wire [5:0]  op_i,
    input  wire        is_bad_cmd_i,

    // Live arg registers (read on async enqueue & sync launch; written immediately)
    input  wire [63:0] live_arg0_i,
    input  wire [63:0] live_arg1_i,
    input  wire [63:0] live_arg2_i,
    input  wire [63:0] live_arg3_i,
    output wire        arg_wr_en_o,

    // Async command FIFO interface
    output wire        fifo_wr_en_o,
    output wire [2:0]  fifo_wr_unit_o,
    output wire [4:0]  fifo_wr_op_o,
    output wire [31:0] fifo_wr_rs1_o,
    output wire [31:0] fifo_wr_rs2_o,
    output wire [63:0] fifo_wr_arg0_o,
    output wire [63:0] fifo_wr_arg1_o,
    output wire [63:0] fifo_wr_arg2_o,
    output wire [63:0] fifo_wr_arg3_o,
    input  wire        fifo_full_i,

    output wire        fifo_rd_en_o,
    input  wire        fifo_empty_i,
    input  wire [2:0]  fifo_unit_i,
    input  wire [4:0]  fifo_op_i,
    input  wire [31:0] fifo_rs1_i,
    input  wire [31:0] fifo_rs2_i,
    input  wire [63:0] fifo_arg0_i,
    input  wire [63:0] fifo_arg1_i,
    input  wire [63:0] fifo_arg2_i,
    input  wire [63:0] fifo_arg3_i,

    // Unit start pulses + registered command payload & snapshotted args
    output reg         sys_start_o,
    output reg         lin_start_o,
    output reg         vec_start_o,
    output reg         attn_start_o,
    output reg  [5:0]  cmd_op_o,
    output reg  [31:0] cmd_rs1_o,
    output reg  [31:0] cmd_rs2_o,
    output reg  [63:0] exec_arg0_o,
    output reg  [63:0] exec_arg1_o,
    output reg  [63:0] exec_arg2_o,
    output reg  [63:0] exec_arg3_o,

    // Unit completion interfaces (registered inside units)
    input  wire        sys_done_i,
    input  wire [31:0] sys_result_i,
    input  wire        lin_done_i,
    input  wire [31:0] lin_result_i,
    input  wire        vec_done_i,
    input  wire [31:0] vec_result_i,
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
    localparam [2:0] UNIT_VEC    = 3'd5;
    localparam [2:0] UNIT_ATTN   = 3'd6;
    localparam [2:0] UNIT_SYS    = 3'd7;

    localparam [5:0] SYS_OP_WAIT = 6'd5;

    localparam [31:0] STATUS_BAD = {2'd1, 30'd0};

    (* max_fanout = 8 *) reg [2:0]  active_unit_r;
    reg        sync_active_r;
    reg        wait_pending_r;
    reg        imm_done_r;
    reg [31:0] imm_out_r;

    // Latched pending command when CPU pulses NPU_start while stalled
    reg        pending_valid_r;
    reg        pending_is_async_r;
    reg [2:0]  pending_unit_r;
    reg [5:0]  pending_op_r;
    reg [31:0] pending_rs1_r;
    reg [31:0] pending_rs2_r;
    reg [63:0] pending_arg0_r;
    reg [63:0] pending_arg1_r;
    reg [63:0] pending_arg2_r;
    reg [63:0] pending_arg3_r;

    // Async completion status tracking (read & cleared by SYS_WAIT)
    reg [1:0]  sticky_err_r;
    reg [29:0] last_async_val_r;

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
            UNIT_VEC: begin
                unit_done_mux = vec_done_i;
                unit_out_mux  = vec_result_i;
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

    // Registered output on both immediate and synchronous unit completions
    // breaks the active_unit_r -> unit_out_mux -> CPU wb_data_reg path at 150 MHz.
    assign npu_done_o   = imm_done_r;
    assign npu_out_o    = imm_out_r;

    // CPU ingress gating: ignore NPU_start while completing, running a sync unit,
    // draining for SYS_WAIT, or holding a latched pending command.
    wire cpu_can_accept = !imm_done_r && !sync_active_r && !wait_pending_r && !pending_valid_r;
    wire cpu_is_wait    = is_run_i && !is_async_i && (unit_sel_i == UNIT_SYS) && (op_i == SYS_OP_WAIT);
    wire cpu_is_sync    = is_run_i && !is_async_i && !cpu_is_wait;
    wire queue_idle     = fifo_empty_i && !busy_o;

    // Immediate arg_wr
    assign arg_wr_en_o = cpu_can_accept && npu_start_i && is_arg_wr_i;

    // FIFO write port: either freshly arrived async cmd or latched pending async cmd
    wire pend_async_push = pending_valid_r && pending_is_async_r && !fifo_full_i;
    wire cpu_async_push  = cpu_can_accept && npu_start_i && is_run_i && is_async_i && !fifo_full_i;

    assign fifo_wr_en_o   = pend_async_push || cpu_async_push;
    assign fifo_wr_unit_o = pending_valid_r ? pending_unit_r    : unit_sel_i;
    assign fifo_wr_op_o   = pending_valid_r ? pending_op_r[4:0] : op_i[4:0];
    assign fifo_wr_rs1_o  = pending_valid_r ? pending_rs1_r     : rs1_i;
    assign fifo_wr_rs2_o  = pending_valid_r ? pending_rs2_r     : rs2_i;
    assign fifo_wr_arg0_o = pending_valid_r ? pending_arg0_r    : live_arg0_i;
    assign fifo_wr_arg1_o = pending_valid_r ? pending_arg1_r    : live_arg1_i;
    assign fifo_wr_arg2_o = pending_valid_r ? pending_arg2_r    : live_arg2_i;
    assign fifo_wr_arg3_o = pending_valid_r ? pending_arg3_r    : live_arg3_i;

    // Launch a queued async command whenever no unit is active and FIFO is non-empty
    // (a sync command can only launch when fifo_empty_i == 1, so these never collide).
    assign fifo_rd_en_o = !busy_o && !fifo_empty_i;

    always @(posedge clk) begin
        if (!rst_n) begin
            active_unit_r      <= UNIT_NONE;
            sync_active_r      <= 1'b0;
            wait_pending_r     <= 1'b0;
            imm_done_r         <= 1'b0;
            imm_out_r          <= 32'd0;
            pending_valid_r    <= 1'b0;
            pending_is_async_r <= 1'b0;
            pending_unit_r     <= 3'd0;
            pending_op_r       <= 6'd0;
            pending_rs1_r      <= 32'd0;
            pending_rs2_r      <= 32'd0;
            pending_arg0_r     <= 64'd0;
            pending_arg1_r     <= 64'd0;
            pending_arg2_r     <= 64'd0;
            pending_arg3_r     <= 64'd0;
            sticky_err_r       <= 2'd0;
            last_async_val_r   <= 30'd0;
            sys_start_o        <= 1'b0;
            lin_start_o        <= 1'b0;
            vec_start_o        <= 1'b0;
            attn_start_o       <= 1'b0;
            cmd_op_o           <= 6'd0;
            cmd_rs1_o          <= 32'd0;
            cmd_rs2_o          <= 32'd0;
            exec_arg0_o        <= 64'd0;
            exec_arg1_o        <= 64'd0;
            exec_arg2_o        <= 64'd0;
            exec_arg3_o        <= 64'd0;
        end else begin
            imm_done_r   <= 1'b0;
            sys_start_o  <= 1'b0;
            lin_start_o  <= 1'b0;
            vec_start_o  <= 1'b0;
            attn_start_o <= 1'b0;

            // 1. Handle running unit completion
            if (unit_done_mux) begin
                active_unit_r <= UNIT_NONE;
                if (sync_active_r) begin
                    sync_active_r <= 1'b0;
                    imm_done_r    <= 1'b1;
                    imm_out_r     <= unit_out_mux;
                end else begin
                    last_async_val_r <= unit_out_mux[29:0];
                    if ((sticky_err_r == 2'd0) && (unit_out_mux[31:30] != 2'd0)) begin
                        sticky_err_r <= unit_out_mux[31:30];
                    end
                end
            end else if (fifo_rd_en_o) begin
                // 2. Pop and launch next queued async command
                cmd_op_o      <= {1'b0, fifo_op_i};
                cmd_rs1_o     <= fifo_rs1_i;
                cmd_rs2_o     <= fifo_rs2_i;
                exec_arg0_o   <= fifo_arg0_i;
                exec_arg1_o   <= fifo_arg1_i;
                exec_arg2_o   <= fifo_arg2_i;
                exec_arg3_o   <= fifo_arg3_i;
                sync_active_r <= 1'b0;
                case (fifo_unit_i)
                    UNIT_SYS: begin
                        if (fifo_op_i == SYS_OP_WAIT[4:0]) begin
                            last_async_val_r <= 30'd0;
                        end else begin
                            active_unit_r <= UNIT_SYS;
                            sys_start_o   <= 1'b1;
                        end
                    end
                    UNIT_LINEAR: begin
                        active_unit_r <= UNIT_LINEAR;
                        lin_start_o   <= 1'b1;
                    end
                    UNIT_ATTN: begin
                        active_unit_r <= UNIT_ATTN;
                        attn_start_o  <= 1'b1;
                    end
                    UNIT_VEC: begin
                        active_unit_r <= UNIT_VEC;
                        vec_start_o   <= 1'b1;
                    end
                    default: begin
                        last_async_val_r <= 30'd0;
                        if (sticky_err_r == 2'd0) begin
                            sticky_err_r <= 2'd1;
                        end
                    end
                endcase
            end

            // 3. Drain pending SYS_WAIT, latched pending cmd, or accept new CPU cmd
            if (wait_pending_r) begin
                if (queue_idle) begin
                    wait_pending_r <= 1'b0;
                    imm_done_r     <= 1'b1;
                    imm_out_r      <= {sticky_err_r, last_async_val_r};
                    sticky_err_r   <= 2'd0;
                end
            end else if (pending_valid_r) begin
                if (pending_is_async_r) begin
                    if (!fifo_full_i) begin
                        pending_valid_r <= 1'b0;
                        imm_done_r      <= 1'b1;
                        imm_out_r       <= 32'd0;
                    end
                end else if (queue_idle) begin
                    pending_valid_r <= 1'b0;
                    cmd_op_o        <= pending_op_r;
                    cmd_rs1_o       <= pending_rs1_r;
                    cmd_rs2_o       <= pending_rs2_r;
                    exec_arg0_o     <= pending_arg0_r;
                    exec_arg1_o     <= pending_arg1_r;
                    exec_arg2_o     <= pending_arg2_r;
                    exec_arg3_o     <= pending_arg3_r;
                    case (pending_unit_r)
                        UNIT_SYS: begin
                            active_unit_r <= UNIT_SYS;
                            sync_active_r <= 1'b1;
                            sys_start_o   <= 1'b1;
                        end
                        UNIT_LINEAR: begin
                            active_unit_r <= UNIT_LINEAR;
                            sync_active_r <= 1'b1;
                            lin_start_o   <= 1'b1;
                        end
                        UNIT_VEC: begin
                            active_unit_r <= UNIT_VEC;
                            sync_active_r <= 1'b1;
                            vec_start_o   <= 1'b1;
                        end
                        UNIT_ATTN: begin
                            active_unit_r <= UNIT_ATTN;
                            sync_active_r <= 1'b1;
                            attn_start_o  <= 1'b1;
                        end
                        default: begin
                            imm_done_r <= 1'b1;
                            imm_out_r  <= STATUS_BAD;
                        end
                    endcase
                end
            end else if (cpu_can_accept && npu_start_i) begin
                if (is_scalar_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= rs1_i + rs2_i + funct7_i;
                end else if (is_arg_wr_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= 32'd0;
                end else if (is_bad_cmd_i) begin
                    imm_done_r <= 1'b1;
                    imm_out_r  <= STATUS_BAD;
                end else if (is_async_i) begin
                    if (!fifo_full_i) begin
                        imm_done_r <= 1'b1;
                        imm_out_r  <= 32'd0;
                    end else begin
                        pending_valid_r    <= 1'b1;
                        pending_is_async_r <= 1'b1;
                        pending_unit_r     <= unit_sel_i;
                        pending_op_r       <= op_i;
                        pending_rs1_r      <= rs1_i;
                        pending_rs2_r      <= rs2_i;
                        pending_arg0_r     <= live_arg0_i;
                        pending_arg1_r     <= live_arg1_i;
                        pending_arg2_r     <= live_arg2_i;
                        pending_arg3_r     <= live_arg3_i;
                    end
                end else if (cpu_is_wait) begin
                    if (queue_idle) begin
                        imm_done_r   <= 1'b1;
                        imm_out_r    <= {sticky_err_r, last_async_val_r};
                        sticky_err_r <= 2'd0;
                    end else begin
                        wait_pending_r <= 1'b1;
                    end
                end else if (cpu_is_sync) begin
                    if (queue_idle) begin
                        cmd_op_o    <= op_i;
                        cmd_rs1_o   <= rs1_i;
                        cmd_rs2_o   <= rs2_i;
                        exec_arg0_o <= live_arg0_i;
                        exec_arg1_o <= live_arg1_i;
                        exec_arg2_o <= live_arg2_i;
                        exec_arg3_o <= live_arg3_i;
                        case (unit_sel_i)
                            UNIT_SYS: begin
                                active_unit_r <= UNIT_SYS;
                                sync_active_r <= 1'b1;
                                sys_start_o   <= 1'b1;
                            end
                            UNIT_LINEAR: begin
                                active_unit_r <= UNIT_LINEAR;
                                sync_active_r <= 1'b1;
                                lin_start_o   <= 1'b1;
                            end
                            UNIT_VEC: begin
                                active_unit_r <= UNIT_VEC;
                                sync_active_r <= 1'b1;
                                vec_start_o   <= 1'b1;
                            end
                            UNIT_ATTN: begin
                                active_unit_r <= UNIT_ATTN;
                                sync_active_r <= 1'b1;
                                attn_start_o  <= 1'b1;
                            end
                            default: begin
                                imm_done_r <= 1'b1;
                                imm_out_r  <= STATUS_BAD;
                            end
                        endcase
                    end else begin
                        pending_valid_r    <= 1'b1;
                        pending_is_async_r <= 1'b0;
                        pending_unit_r     <= unit_sel_i;
                        pending_op_r       <= op_i;
                        pending_rs1_r      <= rs1_i;
                        pending_rs2_r      <= rs2_i;
                        pending_arg0_r     <= live_arg0_i;
                        pending_arg1_r     <= live_arg1_i;
                        pending_arg2_r     <= live_arg2_i;
                        pending_arg3_r     <= live_arg3_i;
                    end
                end
            end
        end
    end

endmodule
