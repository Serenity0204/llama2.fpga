`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Starter NPU Top-Level Stub (Single-Clock 81.25 MHz)
//
// Preserves the exact top-level port list & Xilinx Vivado IP Integrator
// attributes expected by Platform/hw/srcs/sources_1/bd/MMIO/MMIO.bd.
//
// How to extend this module:
//   1. Place your modular RTL submodules under Platform/hw/srcs/npu/<subpkg>/
//      (build_SoC.tcl and npu_ooc.tcl automatically discover all *.v files there).
//   2. Decode CUSTOM-0 commands using funct3_i, funct7_i, rs1_i, rs2_i when
//      NPU_start pulses high; assert NPU_done high for 1 cycle with NPU_out valid.
//   3. Drive the 128-bit M_AXI_* master ports for direct DDR3 burst transfers
//      (remember to clean/invalidate CPU D-cache lines with CacheOps in SW).
//
// Starter example included below:
//   - funct3_i == 4'd0: NPU_out <= rs1_i + rs2_i + funct7_i (1-cycle latency)
//   - all other funct3: NPU_out <= 32'd0
//
// See TUTORIAL.md for a complete step-by-step hardware/software guide.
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
    output reg  [31:0]  NPU_out,
    input  wire         NPU_start,
    output reg          NPU_done,
    input  wire [3:0]   funct3_i,
    input  wire [31:0]  funct7_i,

    // 128-bit AXI4 master interface (tied off to idle in starter stub)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 M_AXI AWADDR" *)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME M_AXI, PROTOCOL AXI4, DATA_WIDTH 128, ID_WIDTH 4, AWUSER_WIDTH 16, ARUSER_WIDTH 16, NUM_READ_OUTSTANDING 8, NUM_WRITE_OUTSTANDING 8, MAX_BURST_LENGTH 64, HAS_REGION 0" *)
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

    // ------------------------------------------------------------------------
    // Idle AXI4 Master Tie-Offs (replace with your DMA engine when needed)
    // ------------------------------------------------------------------------
    assign M_AXI_AWADDR  = 32'd0;
    assign M_AXI_AWLEN   = 8'd0;
    assign M_AXI_AWSIZE  = 3'd4;   // 16 bytes (128-bit beat)
    assign M_AXI_AWBURST = 2'b01;  // INCR
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'd0;
    assign M_AXI_AWUSER  = 16'd0;
    assign M_AXI_AWVALID = 1'b0;

    assign M_AXI_WDATA   = 128'd0;
    assign M_AXI_WSTRB   = 16'hFFFF;
    assign M_AXI_WLAST   = 1'b0;
    assign M_AXI_WVALID  = 1'b0;

    assign M_AXI_BREADY  = 1'b1;

    assign M_AXI_ARADDR  = 32'd0;
    assign M_AXI_ARLEN   = 8'd0;
    assign M_AXI_ARSIZE  = 3'd4;   // 16 bytes (128-bit beat)
    assign M_AXI_ARBURST = 2'b01;  // INCR
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'd0;
    assign M_AXI_ARUSER  = 16'd0;
    assign M_AXI_ARVALID = 1'b0;

    assign M_AXI_RREADY  = 1'b1;

    // ------------------------------------------------------------------------
    // Minimal 1-Cycle CUSTOM-0 Example
    // ------------------------------------------------------------------------
    always @(posedge clk) begin
        if (!rst_n) begin
            NPU_done <= 1'b0;
            NPU_out  <= 32'd0;
        end else begin
            NPU_done <= NPU_start;
            if (NPU_start) begin
                if (funct3_i == 4'd0) begin
                    NPU_out <= rs1_i + rs2_i + funct7_i;
                end else begin
                    NPU_out <= 32'd0;
                end
            end
        end
    end

endmodule
