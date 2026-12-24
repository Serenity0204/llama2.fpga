`timescale 1ns / 1ps

module npu_stub_tb;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;

    reg  [31:0] rs1_i = 32'd0;
    reg  [31:0] rs2_i = 32'd0;
    wire [31:0] NPU_out;
    reg         NPU_start = 1'b0;
    wire        NPU_done;
    reg  [3:0]  funct3_i = 4'd0;
    reg  [31:0] funct7_i = 32'd0;

    wire [31:0]  M_AXI_AWADDR;
    wire [7:0]   M_AXI_AWLEN;
    wire [2:0]   M_AXI_AWSIZE;
    wire [1:0]   M_AXI_AWBURST;
    wire         M_AXI_AWLOCK;
    wire [3:0]   M_AXI_AWCACHE;
    wire [2:0]   M_AXI_AWPROT;
    wire [3:0]   M_AXI_AWQOS;
    wire [15:0]  M_AXI_AWUSER;
    wire         M_AXI_AWVALID;
    wire [127:0] M_AXI_WDATA;
    wire [15:0]  M_AXI_WSTRB;
    wire         M_AXI_WLAST;
    wire         M_AXI_WVALID;
    wire         M_AXI_BREADY;
    wire [31:0]  M_AXI_ARADDR;
    wire [7:0]   M_AXI_ARLEN;
    wire [2:0]   M_AXI_ARSIZE;
    wire [1:0]   M_AXI_ARBURST;
    wire         M_AXI_ARLOCK;
    wire [3:0]   M_AXI_ARCACHE;
    wire [2:0]   M_AXI_ARPROT;
    wire [3:0]   M_AXI_ARQOS;
    wire [15:0]  M_AXI_ARUSER;
    wire         M_AXI_ARVALID;
    wire         M_AXI_RREADY;

    always #5 clk = ~clk;

    NPU dut (
        .clk(clk),
        .rst_n(rst_n),
        .rs1_i(rs1_i),
        .rs2_i(rs2_i),
        .NPU_out(NPU_out),
        .NPU_start(NPU_start),
        .NPU_done(NPU_done),
        .funct3_i(funct3_i),
        .funct7_i(funct7_i),
        .M_AXI_AWADDR(M_AXI_AWADDR),
        .M_AXI_AWLEN(M_AXI_AWLEN),
        .M_AXI_AWSIZE(M_AXI_AWSIZE),
        .M_AXI_AWBURST(M_AXI_AWBURST),
        .M_AXI_AWLOCK(M_AXI_AWLOCK),
        .M_AXI_AWCACHE(M_AXI_AWCACHE),
        .M_AXI_AWPROT(M_AXI_AWPROT),
        .M_AXI_AWQOS(M_AXI_AWQOS),
        .M_AXI_AWUSER(M_AXI_AWUSER),
        .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(1'b1),
        .M_AXI_WDATA(M_AXI_WDATA),
        .M_AXI_WSTRB(M_AXI_WSTRB),
        .M_AXI_WLAST(M_AXI_WLAST),
        .M_AXI_WVALID(M_AXI_WVALID),
        .M_AXI_WREADY(1'b1),
        .M_AXI_BRESP(2'b00),
        .M_AXI_BVALID(1'b0),
        .M_AXI_BREADY(M_AXI_BREADY),
        .M_AXI_ARADDR(M_AXI_ARADDR),
        .M_AXI_ARLEN(M_AXI_ARLEN),
        .M_AXI_ARSIZE(M_AXI_ARSIZE),
        .M_AXI_ARBURST(M_AXI_ARBURST),
        .M_AXI_ARLOCK(M_AXI_ARLOCK),
        .M_AXI_ARCACHE(M_AXI_ARCACHE),
        .M_AXI_ARPROT(M_AXI_ARPROT),
        .M_AXI_ARQOS(M_AXI_ARQOS),
        .M_AXI_ARUSER(M_AXI_ARUSER),
        .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(1'b1),
        .M_AXI_RID(4'd0),
        .M_AXI_RDATA(128'd0),
        .M_AXI_RRESP(2'b00),
        .M_AXI_RLAST(1'b0),
        .M_AXI_RVALID(1'b0),
        .M_AXI_RREADY(M_AXI_RREADY)
    );

    integer errors = 0;

    task automatic run_cmd(
        input [3:0]  f3,
        input [31:0] f7,
        input [31:0] r1,
        input [31:0] r2,
        input [31:0] exp_out,
        input [8*24-1:0] label
    );
        integer wait_cyc;
        begin
            @(negedge clk);
            funct3_i  = f3;
            funct7_i  = f7;
            rs1_i     = r1;
            rs2_i     = r2;
            NPU_start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            NPU_start = 1'b0;
            wait_cyc  = 0;
            while (!NPU_done && wait_cyc < 16) begin
                @(posedge clk);
                #1;
                wait_cyc = wait_cyc + 1;
            end
            #1;
            if (!NPU_done || NPU_out !== exp_out) begin
                $display("FAIL %0s: done=%b out=%08x exp=%08x (wait=%0d)", label, NPU_done, NPU_out, exp_out, wait_cyc);
                errors = errors + 1;
            end else begin
                $display("PASS %0s: out=%08x (wait=%0d)", label, NPU_out, wait_cyc);
            end
            @(posedge clk);
            #1;
            if (NPU_done !== 1'b0) begin
                $display("FAIL %0s: NPU_done did not deassert", label);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        // Reset check
        repeat (2) @(posedge clk);
        #1;
        if (NPU_done !== 1'b0 || NPU_out !== 32'd0) begin
            $display("FAIL reset: done=%b out=%08x", NPU_done, NPU_out);
            errors = errors + 1;
        end
        if (M_AXI_AWVALID !== 1'b0 || M_AXI_WVALID !== 1'b0 || M_AXI_ARVALID !== 1'b0 ||
            M_AXI_BREADY !== 1'b1) begin
            $display("FAIL AXI idle tie-offs");
            errors = errors + 1;
        end

        rst_n = 1'b1;
        @(posedge clk);

        run_cmd(4'd0, 32'd10, 32'd20, 32'd30, 32'd60, "scalar_add");
        run_cmd(4'd7, 32'd64, 32'd0, 32'd0, 32'h4E05_0420, "info");
        run_cmd(4'd4, 32'd0, 32'd1, 32'd2, 32'd0, "arg_write_0");
        run_cmd(4'd7, 32'd16, 32'd0, 32'd0, {2'd1, 30'd0}, "unsupported_f7_16");
        run_cmd(4'd5, 32'd64, 32'd0, 32'd0, {2'd1, 30'd0}, "unsupported_f3_5");

        if (errors == 0) begin
            $display("ALL NPU STUB TESTS PASSED");
        end else begin
            $display("NPU STUB TESTS FAILED: %0d errors", errors);
            $fatal(1);
        end
        $finish;
    end
endmodule
