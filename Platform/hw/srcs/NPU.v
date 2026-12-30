`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Single-clock synchronous NPU top-level (NPU v8).
//
// Pure structural wiring connecting:
//   - npu_cmd_decode, npu_regfile, npu_cmd_fifo (depth 16), npu_dispatcher, npu_perf_cnt
//   - axi_rd_dma (MAX_BURST=256, OUTSTANDING=16, FIFO=32)
//   - axi_wr_dma (MAX_BURST=32, OUTSTANDING=8, FIFO=32)
//   - axi_dma_arbiter
//   - act_sram (128 KiB), act_sram_arbiter
//   - sys_unit (funct3 = 7, INFO = 0x4E08_0880)
//   - linear_unit (funct3 = 4, NVEC = 8, DSP48E1 dual-lane SIMD, EPI_RES32 w/ per-vec shift)
//   - vec_unit (funct3 = 5, batched nvec=1..8 VPU + VEC_EMBED)
//   - attn_unit (funct3 = 6)
//
// Preserves the exact top-level port list & Xilinx interface attributes.
//////////////////////////////////////////////////////////////////////////////////

module NPU (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF M_AXI, ASSOCIATED_RESET rst_n" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire         rst_n,

    // CUSTOM-0 CPU interface
    input  wire [31:0]  rs1_i,
    input  wire [31:0]  rs2_i,
    output wire [31:0]  NPU_out,
    input  wire         NPU_start,
    output wire         NPU_done,
    input  wire [3:0]   funct3_i,
    input  wire [31:0]  funct7_i,

    // 128-bit AXI4 master interface
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI, PROTOCOL AXI4, DATA_WIDTH 128, ID_WIDTH 4, AWUSER_WIDTH 16, ARUSER_WIDTH 16, NUM_READ_OUTSTANDING 16, NUM_WRITE_OUTSTANDING 8, MAX_BURST_LENGTH 256, HAS_REGION 0" *)
    output wire [31:0]  M_AXI_AWADDR,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWLEN" *)
    output wire [7:0]   M_AXI_AWLEN,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWSIZE" *)
    output wire [2:0]   M_AXI_AWSIZE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWBURST" *)
    output wire [1:0]   M_AXI_AWBURST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWLOCK" *)
    output wire         M_AXI_AWLOCK,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWCACHE" *)
    output wire [3:0]   M_AXI_AWCACHE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWPROT" *)
    output wire [2:0]   M_AXI_AWPROT,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWQOS" *)
    output wire [3:0]   M_AXI_AWQOS,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWUSER" *)
    output wire [15:0]  M_AXI_AWUSER,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWVALID" *)
    output wire         M_AXI_AWVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWREADY" *)
    input  wire         M_AXI_AWREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WDATA" *)
    output wire [127:0] M_AXI_WDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WSTRB" *)
    output wire [15:0]  M_AXI_WSTRB,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WLAST" *)
    output wire         M_AXI_WLAST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WVALID" *)
    output wire         M_AXI_WVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI WREADY" *)
    input  wire         M_AXI_WREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BRESP" *)
    input  wire [1:0]   M_AXI_BRESP,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BVALID" *)
    input  wire         M_AXI_BVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI BREADY" *)
    output wire         M_AXI_BREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARADDR" *)
    output wire [31:0]  M_AXI_ARADDR,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARLEN" *)
    output wire [7:0]   M_AXI_ARLEN,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARSIZE" *)
    output wire [2:0]   M_AXI_ARSIZE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARBURST" *)
    output wire [1:0]   M_AXI_ARBURST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARLOCK" *)
    output wire         M_AXI_ARLOCK,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARCACHE" *)
    output wire [3:0]   M_AXI_ARCACHE,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARPROT" *)
    output wire [2:0]   M_AXI_ARPROT,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARQOS" *)
    output wire [3:0]   M_AXI_ARQOS,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARUSER" *)
    output wire [15:0]  M_AXI_ARUSER,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARVALID" *)
    output wire         M_AXI_ARVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI ARREADY" *)
    input  wire         M_AXI_ARREADY,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RID" *)
    input  wire [3:0]   M_AXI_RID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RDATA" *)
    input  wire [127:0] M_AXI_RDATA,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RRESP" *)
    input  wire [1:0]   M_AXI_RRESP,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RLAST" *)
    input  wire         M_AXI_RLAST,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RVALID" *)
    input  wire         M_AXI_RVALID,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI RREADY" *)
    output wire         M_AXI_RREADY
);

    localparam integer NVEC   = 8;
    localparam integer ACT_KB = 128;
    localparam integer ACT_AW = 13;

    // ------------------------------------------------------------------------
    // Command decode, regfile, async command FIFO, dispatcher, perf counters
    // ------------------------------------------------------------------------
    wire        dec_is_scalar, dec_is_arg_wr, dec_is_run, dec_is_async, dec_is_bad_cmd;
    wire [3:0]  dec_arg_idx;
    wire [2:0]  dec_unit_sel;
    wire [5:0]  dec_op;

    wire [63:0] live_arg0, live_arg1, live_arg2, live_arg3;
    wire        arg_wr_en;

    wire        fifo_wr_en, fifo_full, fifo_rd_en, fifo_empty;
    wire [2:0]  fifo_wr_unit, fifo_unit;
    wire [4:0]  fifo_wr_op, fifo_op;
    wire [31:0] fifo_wr_rs1, fifo_wr_rs2, fifo_rs1, fifo_rs2;
    wire [63:0] fifo_wr_arg0, fifo_wr_arg1, fifo_wr_arg2, fifo_wr_arg3;
    wire [63:0] fifo_arg0, fifo_arg1, fifo_arg2, fifo_arg3;
    wire [4:0]  fifo_count;

    wire        sys_start, lin_start, vec_start, attn_start;
    wire [5:0]  cmd_op;
    wire [31:0] cmd_rs1, cmd_rs2;
    wire [63:0] exec_arg0, exec_arg1, exec_arg2, exec_arg3;
    wire [2:0]  active_unit;
    wire        unit_busy;

    wire        sys_done, lin_done, vec_done, attn_done;
    wire [31:0] sys_result, lin_result, vec_result, attn_result;

    wire        cnt_clear;
    wire [31:0] cnt_busy, cnt_rd_beats, cnt_rd_stalls, cnt_wr_beats;
    wire [31:0] vec_shifts;
    wire [7:0]  vec_shift_dirs;

    npu_cmd_decode u_cmd_decode (
        .funct3_i    (funct3_i),
        .funct7_i    (funct7_i),
        .is_scalar_o (dec_is_scalar),
        .is_arg_wr_o (dec_is_arg_wr),
        .arg_idx_o   (dec_arg_idx),
        .is_run_o    (dec_is_run),
        .is_async_o  (dec_is_async),
        .unit_sel_o  (dec_unit_sel),
        .op_o        (dec_op),
        .is_bad_cmd_o(dec_is_bad_cmd)
    );

    npu_regfile u_regfile (
        .clk    (clk),
        .rst_n  (rst_n),
        .wr_en  (arg_wr_en),
        .wr_idx (dec_arg_idx),
        .wr_data({rs2_i, rs1_i}),
        .arg0_o (live_arg0),
        .arg1_o (live_arg1),
        .arg2_o (live_arg2),
        .arg3_o (live_arg3)
    );

    npu_cmd_fifo #(
        .DEPTH(16)
    ) u_cmd_fifo (
        .clk      (clk),
        .rst_n    (rst_n),
        .wr_en_i  (fifo_wr_en),
        .wr_unit_i(fifo_wr_unit),
        .wr_op_i  (fifo_wr_op),
        .wr_rs1_i (fifo_wr_rs1),
        .wr_rs2_i (fifo_wr_rs2),
        .wr_arg0_i(fifo_wr_arg0),
        .wr_arg1_i(fifo_wr_arg1),
        .wr_arg2_i(fifo_wr_arg2),
        .wr_arg3_i(fifo_wr_arg3),
        .full_o   (fifo_full),
        .rd_en_i  (fifo_rd_en),
        .rd_unit_o(fifo_unit),
        .rd_op_o  (fifo_op),
        .rd_rs1_o (fifo_rs1),
        .rd_rs2_o (fifo_rs2),
        .rd_arg0_o(fifo_arg0),
        .rd_arg1_o(fifo_arg1),
        .rd_arg2_o(fifo_arg2),
        .rd_arg3_o(fifo_arg3),
        .empty_o  (fifo_empty),
        .count_o  (fifo_count)
    );

    wire [4:0] _unused_fifo_count = fifo_count;

    npu_dispatcher u_dispatcher (
        .clk           (clk),
        .rst_n         (rst_n),
        .npu_start_i   (NPU_start),
        .rs1_i         (rs1_i),
        .rs2_i         (rs2_i),
        .funct7_i      (funct7_i),
        .is_scalar_i   (dec_is_scalar),
        .is_arg_wr_i   (dec_is_arg_wr),
        .is_run_i      (dec_is_run),
        .is_async_i    (dec_is_async),
        .unit_sel_i    (dec_unit_sel),
        .op_i          (dec_op),
        .is_bad_cmd_i  (dec_is_bad_cmd),
        .live_arg0_i   (live_arg0),
        .live_arg1_i   (live_arg1),
        .live_arg2_i   (live_arg2),
        .live_arg3_i   (live_arg3),
        .arg_wr_en_o   (arg_wr_en),
        .fifo_wr_en_o  (fifo_wr_en),
        .fifo_wr_unit_o(fifo_wr_unit),
        .fifo_wr_op_o  (fifo_wr_op),
        .fifo_wr_rs1_o (fifo_wr_rs1),
        .fifo_wr_rs2_o (fifo_wr_rs2),
        .fifo_wr_arg0_o(fifo_wr_arg0),
        .fifo_wr_arg1_o(fifo_wr_arg1),
        .fifo_wr_arg2_o(fifo_wr_arg2),
        .fifo_wr_arg3_o(fifo_wr_arg3),
        .fifo_full_i   (fifo_full),
        .fifo_rd_en_o  (fifo_rd_en),
        .fifo_empty_i  (fifo_empty),
        .fifo_unit_i   (fifo_unit),
        .fifo_op_i     (fifo_op),
        .fifo_rs1_i    (fifo_rs1),
        .fifo_rs2_i    (fifo_rs2),
        .fifo_arg0_i   (fifo_arg0),
        .fifo_arg1_i   (fifo_arg1),
        .fifo_arg2_i   (fifo_arg2),
        .fifo_arg3_i   (fifo_arg3),
        .sys_start_o  (sys_start),
        .lin_start_o  (lin_start),
        .vec_start_o  (vec_start),
        .attn_start_o (attn_start),
        .cmd_op_o     (cmd_op),
        .cmd_rs1_o    (cmd_rs1),
        .cmd_rs2_o    (cmd_rs2),
        .exec_arg0_o  (exec_arg0),
        .exec_arg1_o  (exec_arg1),
        .exec_arg2_o  (exec_arg2),
        .exec_arg3_o  (exec_arg3),
        .sys_done_i   (sys_done),
        .sys_result_i (sys_result),
        .lin_done_i   (lin_done),
        .lin_result_i (lin_result),
        .vec_done_i   (vec_done),
        .vec_result_i (vec_result),
        .attn_done_i  (attn_done),
        .attn_result_i(attn_result),
        .active_unit_o(active_unit),
        .busy_o       (unit_busy),
        .npu_done_o   (NPU_done),
        .npu_out_o    (NPU_out)
    );

    // ------------------------------------------------------------------------
    // DMA engines & arbiter
    // ------------------------------------------------------------------------
    wire         rd_cmd_valid, rd_cmd_ready, rd_cmd_ready_u, rd_out_valid, rd_out_ready;
    wire [31:0]  rd_cmd_addr, rd_cmd_row_stride;
    wire [23:0]  rd_cmd_row_beats;
    wire [15:0]  rd_cmd_num_rows;
    wire [127:0] rd_out_data;
    wire         rd_busy, rd_busy_u, rd_axi_active, rd_err;

    wire         wr_cmd_valid, wr_cmd_ready, wr_cmd_ready_u, wr_in_valid, wr_in_ready;
    wire [31:0]  wr_cmd_addr;
    wire [23:0]  wr_cmd_total_beats;
    wire [127:0] wr_in_data;
    wire [15:0]  wr_in_strb;
    wire         wr_busy, wr_busy_u, wr_err;

    // Unit DMA client wires
    wire         sys_rd_cmd_valid, sys_rd_out_ready;
    wire [31:0]  sys_rd_cmd_addr, sys_rd_cmd_row_stride;
    wire [23:0]  sys_rd_cmd_row_beats;
    wire [15:0]  sys_rd_cmd_num_rows;
    wire         sys_wr_cmd_valid, sys_wr_in_valid;
    wire [31:0]  sys_wr_cmd_addr;
    wire [23:0]  sys_wr_cmd_total_beats;
    wire [127:0] sys_wr_in_data;
    wire [15:0]  sys_wr_in_strb;

    wire         lin_rd_cmd_valid, lin_rd_out_ready;
    wire [31:0]  lin_rd_cmd_addr, lin_rd_cmd_row_stride;
    wire [23:0]  lin_rd_cmd_row_beats;
    wire [15:0]  lin_rd_cmd_num_rows;
    wire         lin_wr_cmd_valid, lin_wr_in_valid;
    wire [31:0]  lin_wr_cmd_addr;
    wire [23:0]  lin_wr_cmd_total_beats;
    wire [127:0] lin_wr_in_data;
    wire [15:0]  lin_wr_in_strb;

    wire         vec_rd_cmd_valid, vec_rd_out_ready;
    wire [31:0]  vec_rd_cmd_addr, vec_rd_cmd_row_stride;
    wire [23:0]  vec_rd_cmd_row_beats;
    wire [15:0]  vec_rd_cmd_num_rows;

    wire         attn_rd_cmd_valid, attn_rd_out_ready;
    wire [31:0]  attn_rd_cmd_addr, attn_rd_cmd_row_stride;
    wire [23:0]  attn_rd_cmd_row_beats;
    wire [15:0]  attn_rd_cmd_num_rows;
    wire         attn_wr_cmd_valid, attn_wr_in_valid;
    wire [31:0]  attn_wr_cmd_addr;
    wire [23:0]  attn_wr_cmd_total_beats;
    wire [127:0] attn_wr_in_data;
    wire [15:0]  attn_wr_in_strb;

    npu_perf_cnt u_perf_cnt (
        .clk            (clk),
        .rst_n          (rst_n),
        .clear_i        (cnt_clear),
        .unit_busy_i    (unit_busy),
        .rd_dma_busy_i  (rd_axi_active),
        .rd_beat_i      (M_AXI_RVALID && M_AXI_RREADY),
        .wr_beat_i      (M_AXI_WVALID && M_AXI_WREADY),
        .cnt_busy_o     (cnt_busy),
        .cnt_rd_beats_o (cnt_rd_beats),
        .cnt_rd_stalls_o(cnt_rd_stalls),
        .cnt_wr_beats_o (cnt_wr_beats)
    );

    axi_dma_arbiter u_dma_arb (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .active_unit           (active_unit),
        .rd_cmd_ready_in       (rd_cmd_ready),
        .rd_cmd_ready_out      (rd_cmd_ready_u),
        .rd_busy_in            (rd_busy),
        .rd_busy_out           (rd_busy_u),
        .wr_cmd_ready_in       (wr_cmd_ready),
        .wr_cmd_ready_out      (wr_cmd_ready_u),
        .wr_busy_in            (wr_busy),
        .wr_busy_out           (wr_busy_u),
        .sys_rd_cmd_valid      (sys_rd_cmd_valid),
        .sys_rd_cmd_addr       (sys_rd_cmd_addr),
        .sys_rd_cmd_row_beats  (sys_rd_cmd_row_beats),
        .sys_rd_cmd_row_stride (sys_rd_cmd_row_stride),
        .sys_rd_cmd_num_rows   (sys_rd_cmd_num_rows),
        .sys_rd_out_ready      (sys_rd_out_ready),
        .lin_rd_cmd_valid      (lin_rd_cmd_valid),
        .lin_rd_cmd_addr       (lin_rd_cmd_addr),
        .lin_rd_cmd_row_beats  (lin_rd_cmd_row_beats),
        .lin_rd_cmd_row_stride (lin_rd_cmd_row_stride),
        .lin_rd_cmd_num_rows   (lin_rd_cmd_num_rows),
        .lin_rd_out_ready      (lin_rd_out_ready),
        .vec_rd_cmd_valid      (vec_rd_cmd_valid),
        .vec_rd_cmd_addr       (vec_rd_cmd_addr),
        .vec_rd_cmd_row_beats  (vec_rd_cmd_row_beats),
        .vec_rd_cmd_row_stride (vec_rd_cmd_row_stride),
        .vec_rd_cmd_num_rows   (vec_rd_cmd_num_rows),
        .vec_rd_out_ready      (vec_rd_out_ready),
        .attn_rd_cmd_valid     (attn_rd_cmd_valid),
        .attn_rd_cmd_addr      (attn_rd_cmd_addr),
        .attn_rd_cmd_row_beats (attn_rd_cmd_row_beats),
        .attn_rd_cmd_row_stride(attn_rd_cmd_row_stride),
        .attn_rd_cmd_num_rows  (attn_rd_cmd_num_rows),
        .attn_rd_out_ready     (attn_rd_out_ready),
        .rd_cmd_valid          (rd_cmd_valid),
        .rd_cmd_addr           (rd_cmd_addr),
        .rd_cmd_row_beats      (rd_cmd_row_beats),
        .rd_cmd_row_stride     (rd_cmd_row_stride),
        .rd_cmd_num_rows       (rd_cmd_num_rows),
        .rd_out_ready          (rd_out_ready),
        .sys_wr_cmd_valid      (sys_wr_cmd_valid),
        .sys_wr_cmd_addr       (sys_wr_cmd_addr),
        .sys_wr_cmd_total_beats(sys_wr_cmd_total_beats),
        .sys_wr_in_valid       (sys_wr_in_valid),
        .sys_wr_in_data        (sys_wr_in_data),
        .sys_wr_in_strb        (sys_wr_in_strb),
        .lin_wr_cmd_valid      (lin_wr_cmd_valid),
        .lin_wr_cmd_addr       (lin_wr_cmd_addr),
        .lin_wr_cmd_total_beats(lin_wr_cmd_total_beats),
        .lin_wr_in_valid       (lin_wr_in_valid),
        .lin_wr_in_data        (lin_wr_in_data),
        .lin_wr_in_strb        (lin_wr_in_strb),
        .attn_wr_cmd_valid     (attn_wr_cmd_valid),
        .attn_wr_cmd_addr      (attn_wr_cmd_addr),
        .attn_wr_cmd_total_beats(attn_wr_cmd_total_beats),
        .attn_wr_in_valid      (attn_wr_in_valid),
        .attn_wr_in_data       (attn_wr_in_data),
        .attn_wr_in_strb       (attn_wr_in_strb),
        .wr_cmd_valid          (wr_cmd_valid),
        .wr_cmd_addr           (wr_cmd_addr),
        .wr_cmd_total_beats    (wr_cmd_total_beats),
        .wr_in_valid           (wr_in_valid),
        .wr_in_data            (wr_in_data),
        .wr_in_strb            (wr_in_strb)
    );

    axi_rd_dma #(
        .MAX_BURST      (256),
        .MAX_OUTSTANDING(16),
        .FIFO_DEPTH     (32)
    ) u_rd_dma (
        .clk           (clk),
        .rst_n         (rst_n),
        .cmd_valid     (rd_cmd_valid),
        .cmd_ready     (rd_cmd_ready),
        .cmd_addr      (rd_cmd_addr),
        .cmd_row_beats (rd_cmd_row_beats),
        .cmd_row_stride(rd_cmd_row_stride),
        .cmd_num_rows  (rd_cmd_num_rows),
        .out_valid     (rd_out_valid),
        .out_data      (rd_out_data),
        .out_ready     (rd_out_ready),
        .busy_o        (rd_busy),
        .axi_active_o  (rd_axi_active),
        .err_o         (rd_err),
        .M_AXI_ARADDR  (M_AXI_ARADDR),
        .M_AXI_ARLEN   (M_AXI_ARLEN),
        .M_AXI_ARSIZE  (M_AXI_ARSIZE),
        .M_AXI_ARBURST (M_AXI_ARBURST),
        .M_AXI_ARLOCK  (M_AXI_ARLOCK),
        .M_AXI_ARCACHE (M_AXI_ARCACHE),
        .M_AXI_ARPROT  (M_AXI_ARPROT),
        .M_AXI_ARQOS   (M_AXI_ARQOS),
        .M_AXI_ARUSER  (M_AXI_ARUSER),
        .M_AXI_ARVALID (M_AXI_ARVALID),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RID     (M_AXI_RID),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (M_AXI_RREADY)
    );

    axi_wr_dma #(
        .MAX_BURST      (32),
        .MAX_OUTSTANDING(8),
        .FIFO_DEPTH     (32)
    ) u_wr_dma (
        .clk            (clk),
        .rst_n          (rst_n),
        .cmd_valid      (wr_cmd_valid),
        .cmd_ready      (wr_cmd_ready),
        .cmd_addr       (wr_cmd_addr),
        .cmd_total_beats(wr_cmd_total_beats),
        .in_valid       (wr_in_valid),
        .in_ready       (wr_in_ready),
        .in_data        (wr_in_data),
        .in_strb        (wr_in_strb),
        .busy_o         (wr_busy),
        .err_o          (wr_err),
        .M_AXI_AWADDR   (M_AXI_AWADDR),
        .M_AXI_AWLEN    (M_AXI_AWLEN),
        .M_AXI_AWSIZE   (M_AXI_AWSIZE),
        .M_AXI_AWBURST  (M_AXI_AWBURST),
        .M_AXI_AWLOCK   (M_AXI_AWLOCK),
        .M_AXI_AWCACHE  (M_AXI_AWCACHE),
        .M_AXI_AWPROT   (M_AXI_AWPROT),
        .M_AXI_AWQOS    (M_AXI_AWQOS),
        .M_AXI_AWUSER   (M_AXI_AWUSER),
        .M_AXI_AWVALID  (M_AXI_AWVALID),
        .M_AXI_AWREADY  (M_AXI_AWREADY),
        .M_AXI_WDATA    (M_AXI_WDATA),
        .M_AXI_WSTRB    (M_AXI_WSTRB),
        .M_AXI_WLAST    (M_AXI_WLAST),
        .M_AXI_WVALID   (M_AXI_WVALID),
        .M_AXI_WREADY   (M_AXI_WREADY),
        .M_AXI_BRESP    (M_AXI_BRESP),
        .M_AXI_BVALID   (M_AXI_BVALID),
        .M_AXI_BREADY   (M_AXI_BREADY)
    );

    // ------------------------------------------------------------------------
    // Activation SRAM (128 KiB) & arbiter
    // ------------------------------------------------------------------------
    wire              sram_wr_en, sram_rd_en;
    wire [ACT_AW-1:0] sram_wr_addr, sram_rd_addr;
    wire [127:0]      sram_wr_data, sram_rd_data;
    wire [15:0]       sram_wr_strb;

    wire              sys_sram_wr_en, sys_sram_rd_en;
    wire [ACT_AW-1:0] sys_sram_wr_addr, sys_sram_rd_addr;
    wire [127:0]      sys_sram_wr_data;
    wire [15:0]       sys_sram_wr_strb;

    wire              lin_sram_wr_en, lin_sram_rd_en;
    wire [ACT_AW-1:0] lin_sram_wr_addr, lin_sram_rd_addr;
    wire [127:0]      lin_sram_wr_data;
    wire [15:0]       lin_sram_wr_strb;

    wire              vec_sram_wr_en, vec_sram_rd_en;
    wire [ACT_AW-1:0] vec_sram_wr_addr, vec_sram_rd_addr;
    wire [127:0]      vec_sram_wr_data;
    wire [15:0]       vec_sram_wr_strb;

    wire              attn_sram_wr_en, attn_sram_rd_en;
    wire [ACT_AW-1:0] attn_sram_wr_addr, attn_sram_rd_addr;
    wire [127:0]      attn_sram_wr_data;
    wire [15:0]       attn_sram_wr_strb;

    act_sram_arbiter #(
        .AW(ACT_AW)
    ) u_sram_arb (
        .active_unit (active_unit),
        .sys_wr_en   (sys_sram_wr_en),
        .sys_wr_addr (sys_sram_wr_addr),
        .sys_wr_data (sys_sram_wr_data),
        .sys_wr_strb (sys_sram_wr_strb),
        .sys_rd_en   (sys_sram_rd_en),
        .sys_rd_addr (sys_sram_rd_addr),
        .lin_wr_en   (lin_sram_wr_en),
        .lin_wr_addr (lin_sram_wr_addr),
        .lin_wr_data (lin_sram_wr_data),
        .lin_wr_strb (lin_sram_wr_strb),
        .lin_rd_en   (lin_sram_rd_en),
        .lin_rd_addr (lin_sram_rd_addr),
        .vec_wr_en   (vec_sram_wr_en),
        .vec_wr_addr (vec_sram_wr_addr),
        .vec_wr_data (vec_sram_wr_data),
        .vec_wr_strb (vec_sram_wr_strb),
        .vec_rd_en   (vec_sram_rd_en),
        .vec_rd_addr (vec_sram_rd_addr),
        .attn_wr_en  (attn_sram_wr_en),
        .attn_wr_addr(attn_sram_wr_addr),
        .attn_wr_data(attn_sram_wr_data),
        .attn_wr_strb(attn_sram_wr_strb),
        .attn_rd_en  (attn_sram_rd_en),
        .attn_rd_addr(attn_sram_rd_addr),
        .sram_wr_en  (sram_wr_en),
        .sram_wr_addr(sram_wr_addr),
        .sram_wr_data(sram_wr_data),
        .sram_wr_strb(sram_wr_strb),
        .sram_rd_en  (sram_rd_en),
        .sram_rd_addr(sram_rd_addr)
    );

    act_sram #(
        .AW(ACT_AW)
    ) u_act_sram (
        .clk    (clk),
        .wr_en  (sram_wr_en),
        .wr_addr(sram_wr_addr),
        .wr_data(sram_wr_data),
        .wr_strb(sram_wr_strb),
        .rd_en  (sram_rd_en),
        .rd_addr(sram_rd_addr),
        .rd_data(sram_rd_data)
    );

    // ------------------------------------------------------------------------
    // Execution units
    // ------------------------------------------------------------------------
    sys_unit #(
        .NVEC  (NVEC),
        .ACT_KB(ACT_KB),
        .ACT_AW(ACT_AW)
    ) u_sys (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start_i             (sys_start),
        .op_i                (cmd_op),
        .rs1_i               (cmd_rs1),
        .rs2_i               (cmd_rs2),
        .done_o              (sys_done),
        .result_o            (sys_result),
        .cnt_clear_o         (cnt_clear),
        .cnt_busy_i          (cnt_busy),
        .cnt_rd_beats_i      (cnt_rd_beats),
        .cnt_rd_stalls_i     (cnt_rd_stalls),
        .cnt_wr_beats_i      (cnt_wr_beats),
        .vec_shifts_i        (vec_shifts),
        .vec_shift_dirs_i    (vec_shift_dirs),
        .rd_cmd_valid_o      (sys_rd_cmd_valid),
        .rd_cmd_ready_i      (rd_cmd_ready_u),
        .rd_cmd_addr_o       (sys_rd_cmd_addr),
        .rd_cmd_row_beats_o  (sys_rd_cmd_row_beats),
        .rd_cmd_row_stride_o (sys_rd_cmd_row_stride),
        .rd_cmd_num_rows_o   (sys_rd_cmd_num_rows),
        .rd_out_valid_i      (rd_out_valid),
        .rd_out_data_i       (rd_out_data),
        .rd_out_ready_o      (sys_rd_out_ready),
        .rd_busy_i           (rd_busy_u),
        .rd_err_i            (rd_err),
        .wr_cmd_valid_o      (sys_wr_cmd_valid),
        .wr_cmd_ready_i      (wr_cmd_ready_u),
        .wr_cmd_addr_o       (sys_wr_cmd_addr),
        .wr_cmd_total_beats_o(sys_wr_cmd_total_beats),
        .wr_in_valid_o       (sys_wr_in_valid),
        .wr_in_ready_i       (wr_in_ready),
        .wr_in_data_o        (sys_wr_in_data),
        .wr_in_strb_o        (sys_wr_in_strb),
        .wr_busy_i           (wr_busy_u),
        .wr_err_i            (wr_err),
        .sram_wr_en_o        (sys_sram_wr_en),
        .sram_wr_addr_o      (sys_sram_wr_addr),
        .sram_wr_data_o      (sys_sram_wr_data),
        .sram_wr_strb_o      (sys_sram_wr_strb),
        .sram_rd_en_o        (sys_sram_rd_en),
        .sram_rd_addr_o      (sys_sram_rd_addr),
        .sram_rd_data_i      (sram_rd_data)
    );

    linear_unit #(
        .NVEC  (NVEC),
        .ACT_AW(ACT_AW)
    ) u_linear (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start_i             (lin_start),
        .op_i                (cmd_op),
        .mode_i              (cmd_rs1),
        .res32_shifts_i      (cmd_rs2),
        .arg0_i              (exec_arg0),
        .arg1_i              (exec_arg1),
        .arg2_i              (exec_arg2),
        .done_o              (lin_done),
        .result_o            (lin_result),
        .rd_cmd_valid_o      (lin_rd_cmd_valid),
        .rd_cmd_ready_i      (rd_cmd_ready_u),
        .rd_cmd_addr_o       (lin_rd_cmd_addr),
        .rd_cmd_row_beats_o  (lin_rd_cmd_row_beats),
        .rd_cmd_row_stride_o (lin_rd_cmd_row_stride),
        .rd_cmd_num_rows_o   (lin_rd_cmd_num_rows),
        .rd_out_valid_i      (rd_out_valid),
        .rd_out_data_i       (rd_out_data),
        .rd_out_ready_o      (lin_rd_out_ready),
        .rd_busy_i           (rd_busy_u),
        .rd_err_i            (rd_err),
        .wr_cmd_valid_o      (lin_wr_cmd_valid),
        .wr_cmd_ready_i      (wr_cmd_ready_u),
        .wr_cmd_addr_o       (lin_wr_cmd_addr),
        .wr_cmd_total_beats_o(lin_wr_cmd_total_beats),
        .wr_in_valid_o       (lin_wr_in_valid),
        .wr_in_ready_i       (wr_in_ready),
        .wr_in_data_o        (lin_wr_in_data),
        .wr_in_strb_o        (lin_wr_in_strb),
        .wr_busy_i           (wr_busy_u),
        .wr_err_i            (wr_err),
        .sram_wr_en_o        (lin_sram_wr_en),
        .sram_wr_addr_o      (lin_sram_wr_addr),
        .sram_wr_data_o      (lin_sram_wr_data),
        .sram_wr_strb_o      (lin_sram_wr_strb),
        .sram_rd_en_o        (lin_sram_rd_en),
        .sram_rd_addr_o      (lin_sram_rd_addr),
        .sram_rd_data_i      (sram_rd_data)
    );

    vec_unit #(
        .ACT_AW(ACT_AW)
    ) u_vec (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start_i             (vec_start),
        .op_i                (cmd_op),
        .rs1_i               (cmd_rs1),
        .rs2_i               (cmd_rs2),
        .arg0_i              (exec_arg0),
        .arg1_i              (exec_arg1),
        .arg2_i              (exec_arg2),
        .vec_shifts_o        (vec_shifts),
        .vec_shift_dirs_o    (vec_shift_dirs),
        .done_o              (vec_done),
        .result_o            (vec_result),
        .rd_cmd_valid_o      (vec_rd_cmd_valid),
        .rd_cmd_ready_i      (rd_cmd_ready_u),
        .rd_cmd_addr_o       (vec_rd_cmd_addr),
        .rd_cmd_row_beats_o  (vec_rd_cmd_row_beats),
        .rd_cmd_row_stride_o (vec_rd_cmd_row_stride),
        .rd_cmd_num_rows_o   (vec_rd_cmd_num_rows),
        .rd_out_valid_i      (rd_out_valid),
        .rd_out_data_i       (rd_out_data),
        .rd_out_ready_o      (vec_rd_out_ready),
        .rd_busy_i           (rd_busy_u),
        .rd_err_i            (rd_err),
        .sram_wr_en_o        (vec_sram_wr_en),
        .sram_wr_addr_o      (vec_sram_wr_addr),
        .sram_wr_data_o      (vec_sram_wr_data),
        .sram_wr_strb_o      (vec_sram_wr_strb),
        .sram_rd_en_o        (vec_sram_rd_en),
        .sram_rd_addr_o      (vec_sram_rd_addr),
        .sram_rd_data_i      (sram_rd_data)
    );

    attn_unit #(
        .ACT_AW(ACT_AW)
    ) u_attn (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start_i             (attn_start),
        .op_i                (cmd_op),
        .rs1_i               (cmd_rs1),
        .rs2_i               (cmd_rs2),
        .arg0_i              (exec_arg0),
        .arg1_i              (exec_arg1),
        .arg2_i              (exec_arg2),
        .arg3_i              (exec_arg3),
        .done_o              (attn_done),
        .result_o            (attn_result),
        .rd_cmd_valid_o      (attn_rd_cmd_valid),
        .rd_cmd_ready_i      (rd_cmd_ready_u),
        .rd_cmd_addr_o       (attn_rd_cmd_addr),
        .rd_cmd_row_beats_o  (attn_rd_cmd_row_beats),
        .rd_cmd_row_stride_o (attn_rd_cmd_row_stride),
        .rd_cmd_num_rows_o   (attn_rd_cmd_num_rows),
        .rd_out_valid_i      (rd_out_valid),
        .rd_out_data_i       (rd_out_data),
        .rd_out_ready_o      (attn_rd_out_ready),
        .rd_busy_i           (rd_busy_u),
        .rd_err_i            (rd_err),
        .wr_cmd_valid_o      (attn_wr_cmd_valid),
        .wr_cmd_ready_i      (wr_cmd_ready_u),
        .wr_cmd_addr_o       (attn_wr_cmd_addr),
        .wr_cmd_total_beats_o(attn_wr_cmd_total_beats),
        .wr_in_valid_o       (attn_wr_in_valid),
        .wr_in_ready_i       (wr_in_ready),
        .wr_in_data_o        (attn_wr_in_data),
        .wr_in_strb_o        (attn_wr_in_strb),
        .wr_busy_i           (wr_busy_u),
        .wr_err_i            (wr_err),
        .sram_wr_en_o        (attn_sram_wr_en),
        .sram_wr_addr_o      (attn_sram_wr_addr),
        .sram_wr_data_o      (attn_sram_wr_data),
        .sram_wr_strb_o      (attn_sram_wr_strb),
        .sram_rd_en_o        (attn_sram_rd_en),
        .sram_rd_addr_o      (attn_sram_rd_addr),
        .sram_rd_data_i      (sram_rd_data)
    );

endmodule
