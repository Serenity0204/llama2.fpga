`timescale 1ns / 1ps

module cpu_smoke_tb;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #6.154 clk = ~clk; // 81.25 MHz

    // I-cache bus
    reg          ibus_rm_rdy = 1'b1;
    reg          ibus_rm_success = 1'b0;
    reg          ibus_rm_complete = 1'b0;
    reg  [255:0] ibus_rm_data = 256'd0;
    wire         ibus_req_rm;
    wire [31:0]  ibus_rm_addr;

    // D-cache bus
    wire [31:0]  dbus_rm_addr;
    reg          dbus_rm_rdy = 1'b1;
    reg  [255:0] dbus_rm_data = 256'd0;
    reg          dbus_rm_success = 1'b0;
    reg          dbus_rm_complete = 1'b0;
    wire         dbus_rm_vld;

    reg          dbus_wm_rdy = 1'b1;
    wire [255:0] dbus_wm_data;
    wire         dbus_wm_vld;
    reg          dbus_wm_success = 1'b0;
    reg          dbus_wm_complete = 1'b0;

    // AXI4-Lite MMIO (UART Lite)
    wire         m_axi_lite_awvalid;
    reg          m_axi_lite_awready = 1'b1;
    wire [31:0]  m_axi_lite_awaddr;
    wire         m_axi_lite_wvalid;
    reg          m_axi_lite_wready = 1'b1;
    wire [31:0]  m_axi_lite_wdata;
    wire [ 3:0]  m_axi_lite_wstrb;
    reg          m_axi_lite_bvalid = 1'b0;
    wire         m_axi_lite_bready;
    reg  [ 1:0]  m_axi_lite_bresp = 2'b00;
    wire         m_axi_lite_arvalid;
    reg          m_axi_lite_arready = 1'b1;
    wire [31:0]  m_axi_lite_araddr;
    reg          m_axi_lite_rvalid = 1'b0;
    wire         m_axi_lite_rready;
    reg  [31:0]  m_axi_lite_rdata = 32'd0;
    reg  [ 1:0]  m_axi_lite_rresp = 2'b00;

    // NPU stub wires
    wire [31:0] npu_rs1, npu_rs2, npu_out, npu_funct7;
    wire        npu_start, npu_done;
    wire [ 3:0] npu_funct3;

    CPU dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .ibus_rm_rdy      (ibus_rm_rdy),
        .ibus_rm_success  (ibus_rm_success),
        .ibus_rm_complete (ibus_rm_complete),
        .ibus_rm_data     (ibus_rm_data),
        .ibus_req_rm      (ibus_req_rm),
        .ibus_rm_addr     (ibus_rm_addr),
        .dbus_rm_addr     (dbus_rm_addr),
        .dbus_rm_rdy      (dbus_rm_rdy),
        .dbus_rm_data     (dbus_rm_data),
        .dbus_rm_success  (dbus_rm_success),
        .dbus_rm_complete (dbus_rm_complete),
        .dbus_rm_vld      (dbus_rm_vld),
        .dbus_wm_rdy      (dbus_wm_rdy),
        .dbus_wm_data     (dbus_wm_data),
        .dbus_wm_vld      (dbus_wm_vld),
        .dbus_wm_success  (dbus_wm_success),
        .dbus_wm_complete (dbus_wm_complete),
        .m_axi_lite_awvalid(m_axi_lite_awvalid),
        .m_axi_lite_awready(m_axi_lite_awready),
        .m_axi_lite_awaddr (m_axi_lite_awaddr),
        .m_axi_lite_wvalid (m_axi_lite_wvalid),
        .m_axi_lite_wready (m_axi_lite_wready),
        .m_axi_lite_wdata  (m_axi_lite_wdata),
        .m_axi_lite_wstrb  (m_axi_lite_wstrb),
        .m_axi_lite_bvalid (m_axi_lite_bvalid),
        .m_axi_lite_bready (m_axi_lite_bready),
        .m_axi_lite_bresp  (m_axi_lite_bresp),
        .m_axi_lite_arvalid(m_axi_lite_arvalid),
        .m_axi_lite_arready(m_axi_lite_arready),
        .m_axi_lite_araddr (m_axi_lite_araddr),
        .m_axi_lite_rvalid (m_axi_lite_rvalid),
        .m_axi_lite_rready (m_axi_lite_rready),
        .m_axi_lite_rdata  (m_axi_lite_rdata),
        .m_axi_lite_rresp  (m_axi_lite_rresp),
        .npu_rs1          (npu_rs1),
        .npu_rs2          (npu_rs2),
        .npu_out          (npu_out),
        .npu_start        (npu_start),
        .npu_done         (npu_done),
        .npu_funct3       (npu_funct3),
        .npu_funct7       (npu_funct7)
    );

    // Real single-clock NPU stub
    NPU u_npu (
        .clk           (clk),
        .rst_n         (rst_n),
        .rs1_i         (npu_rs1),
        .rs2_i         (npu_rs2),
        .NPU_out       (npu_out),
        .NPU_start     (npu_start),
        .NPU_done      (npu_done),
        .funct3_i      (npu_funct3),
        .funct7_i      (npu_funct7),
        .M_AXI_AWREADY (1'b0),
        .M_AXI_WREADY  (1'b0),
        .M_AXI_BRESP   (2'b00),
        .M_AXI_BVALID  (1'b0),
        .M_AXI_ARREADY (1'b0),
        .M_AXI_RID     (4'd0),
        .M_AXI_RDATA   (128'd0),
        .M_AXI_RRESP   (2'b00),
        .M_AXI_RLAST   (1'b0),
        .M_AXI_RVALID  (1'b0)
    );

    // 256 KB DDR backing store starting at 0x6000_0000 (8192 x 256-bit lines)
    localparam DDR_LINES = 8192;
    reg [255:0] ddr [0:DDR_LINES-1];

    function integer ddr_idx(input [31:0] addr);
        ddr_idx = (addr - 32'h6000_0000) >> 5;
    endfunction

    task put_word(input [31:0] addr, input [31:0] val);
        integer li, wi;
        begin
            li = ddr_idx(addr);
            wi = addr[4:2];
            ddr[li][wi*32 +: 32] = val;
        end
    endtask

    function [31:0] get_word(input [31:0] addr);
        integer li, wi;
        begin
            li = ddr_idx(addr);
            wi = addr[4:2];
            get_word = ddr[li][wi*32 +: 32];
        end
    endfunction

    // RV32IM + Zicbom + CUSTOM-0 instruction encoders
    function [31:0] R_TYPE(input [6:0] f7, input [4:0] rs2, input [4:0] rs1, input [2:0] f3, input [4:0] rd, input [6:0] op);
        R_TYPE = {f7, rs2, rs1, f3, rd, op};
    endfunction
    function [31:0] I_TYPE(input signed [11:0] imm, input [4:0] rs1, input [2:0] f3, input [4:0] rd, input [6:0] op);
        I_TYPE = {imm, rs1, f3, rd, op};
    endfunction
    function [31:0] S_TYPE(input signed [11:0] imm, input [4:0] rs2, input [4:0] rs1, input [2:0] f3, input [6:0] op);
        S_TYPE = {imm[11:5], rs2, rs1, f3, imm[4:0], op};
    endfunction
    function [31:0] B_TYPE(input signed [12:0] imm, input [4:0] rs2, input [4:0] rs1, input [2:0] f3);
        B_TYPE = {imm[12], imm[10:5], rs2, rs1, f3, imm[4:1], imm[11], 7'b1100011};
    endfunction
    function [31:0] U_TYPE(input [19:0] imm20, input [4:0] rd, input [6:0] op);
        U_TYPE = {imm20, rd, op};
    endfunction
    function [31:0] J_TYPE(input signed [20:0] imm, input [4:0] rd);
        J_TYPE = {imm[20], imm[10:1], imm[11], imm[19:12], rd, 7'b1101111};
    endfunction

    function [31:0] ADDI(input [4:0] rd, input [4:0] rs1, input signed [11:0] imm);
        ADDI = I_TYPE(imm, rs1, 3'b000, rd, 7'b0010011);
    endfunction
    function [31:0] LUI(input [4:0] rd, input [19:0] imm20);
        LUI = U_TYPE(imm20, rd, 7'b0110111);
    endfunction
    function [31:0] ADD(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        ADD = R_TYPE(7'b0000000, rs2, rs1, 3'b000, rd, 7'b0110011);
    endfunction
    function [31:0] SUB(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        SUB = R_TYPE(7'b0100000, rs2, rs1, 3'b000, rd, 7'b0110011);
    endfunction
    function [31:0] MUL(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        MUL = R_TYPE(7'b0000001, rs2, rs1, 3'b000, rd, 7'b0110011);
    endfunction
    function [31:0] DIV(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        DIV = R_TYPE(7'b0000001, rs2, rs1, 3'b100, rd, 7'b0110011);
    endfunction
    function [31:0] REM(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        REM = R_TYPE(7'b0000001, rs2, rs1, 3'b110, rd, 7'b0110011);
    endfunction
    function [31:0] LW(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LW = I_TYPE(imm, rs1, 3'b010, rd, 7'b0000011);
    endfunction
    function [31:0] LH(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LH = I_TYPE(imm, rs1, 3'b001, rd, 7'b0000011);
    endfunction
    function [31:0] LBU(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LBU = I_TYPE(imm, rs1, 3'b100, rd, 7'b0000011);
    endfunction
    function [31:0] LB(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LB = I_TYPE(imm, rs1, 3'b000, rd, 7'b0000011);
    endfunction
    function [31:0] SW(input [4:0] rs2, input signed [11:0] imm, input [4:0] rs1);
        SW = S_TYPE(imm, rs2, rs1, 3'b010, 7'b0100011);
    endfunction
    function [31:0] SB(input [4:0] rs2, input signed [11:0] imm, input [4:0] rs1);
        SB = S_TYPE(imm, rs2, rs1, 3'b000, 7'b0100011);
    endfunction
    function [31:0] SH(input [4:0] rs2, input signed [11:0] imm, input [4:0] rs1);
        SH = S_TYPE(imm, rs2, rs1, 3'b001, 7'b0100011);
    endfunction
    function [31:0] BEQ(input [4:0] rs1, input [4:0] rs2, input signed [12:0] imm);
        BEQ = B_TYPE(imm, rs2, rs1, 3'b000);
    endfunction
    function [31:0] BNE(input [4:0] rs1, input [4:0] rs2, input signed [12:0] imm);
        BNE = B_TYPE(imm, rs2, rs1, 3'b001);
    endfunction
    function [31:0] BLT(input [4:0] rs1, input [4:0] rs2, input signed [12:0] imm);
        BLT = B_TYPE(imm, rs2, rs1, 3'b100);
    endfunction
    function [31:0] BGE(input [4:0] rs1, input [4:0] rs2, input signed [12:0] imm);
        BGE = B_TYPE(imm, rs2, rs1, 3'b101);
    endfunction
    function [31:0] JAL(input [4:0] rd, input signed [20:0] imm);
        JAL = J_TYPE(imm, rd);
    endfunction
    function [31:0] JALR(input [4:0] rd, input [4:0] rs1, input signed [11:0] imm);
        JALR = I_TYPE(imm, rs1, 3'b000, rd, 7'b1100111);
    endfunction
    function [31:0] CSRRS(input [4:0] rd, input [11:0] csr, input [4:0] rs1);
        CSRRS = {csr, rs1, 3'b010, rd, 7'b1110011};
    endfunction
    function [31:0] CBO_CLEAN(input [4:0] rs1);
        CBO_CLEAN = {12'h001, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] CBO_INVAL(input [4:0] rs1);
        CBO_INVAL = {12'h000, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] FENCE_I(input dummy);
        FENCE_I = 32'h0000100F;
    endfunction
    function [31:0] CUSTOM0(input [6:0] f7, input [4:0] rs2, input [4:0] rs1, input [2:0] f3, input [4:0] rd);
        CUSTOM0 = R_TYPE(f7, rs2, rs1, f3, rd, 7'b0001011);
    endfunction

    // Emit program into DDR starting at 0x6000_0000
    reg [31:0] pc_emit;
    task emit(input [31:0] insn);
        begin
            put_word(pc_emit, insn);
            pc_emit = pc_emit + 4;
        end
    endtask

    integer i;
    integer errors = 0;

    // UART Lite TX/RX tracking
    reg [7:0] uart_tx_log [0:63];
    integer   uart_tx_cnt = 0;
    reg       send_D = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axi_lite_bvalid <= 1'b0;
            m_axi_lite_rvalid <= 1'b0;
            m_axi_lite_rdata  <= 32'd0;
            uart_tx_cnt       <= 0;
            send_D            <= 1'b1;
        end else begin
            // Write channel
            if (m_axi_lite_bvalid && m_axi_lite_bready)
                m_axi_lite_bvalid <= 1'b0;
            if (m_axi_lite_awvalid && m_axi_lite_wvalid && !m_axi_lite_bvalid) begin
                m_axi_lite_bvalid <= 1'b1;
                if (m_axi_lite_awaddr == 32'h4000_5004) begin
                    uart_tx_log[uart_tx_cnt] <= m_axi_lite_wdata[7:0];
                    uart_tx_cnt <= uart_tx_cnt + 1;
                end
            end

            // Read channel
            if (m_axi_lite_rvalid && m_axi_lite_rready)
                m_axi_lite_rvalid <= 1'b0;
            if (m_axi_lite_arvalid && !m_axi_lite_rvalid) begin
                m_axi_lite_rvalid <= 1'b1;
                if (m_axi_lite_araddr == 32'h4000_5008) begin
                    // STATUS: TX not full (0), RX valid once SYNC has been sent
                    m_axi_lite_rdata <= (uart_tx_cnt >= 4 && send_D) ? 32'h0000_0001 : 32'h0000_0000;
                end else if (m_axi_lite_araddr == 32'h4000_5000) begin
                    m_axi_lite_rdata <= 32'h0000_0044; // 'D'
                    send_D <= 1'b0;
                end else begin
                    m_axi_lite_rdata <= 32'h0;
                end
            end
        end
    end

    // I-bus memory responder (2-cycle latency)
    reg [1:0]  ibus_cnt = 0;
    reg [31:0] ibus_addr_q = 0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ibus_rm_rdy <= 1'b1;
            ibus_rm_complete <= 1'b0;
            ibus_rm_success <= 1'b0;
            ibus_cnt <= 0;
        end else begin
            ibus_rm_complete <= 1'b0;
            ibus_rm_success  <= 1'b0;
            if (ibus_cnt == 0 && ibus_req_rm) begin
                ibus_rm_rdy <= 1'b0;
                ibus_addr_q <= ibus_rm_addr;
                ibus_cnt    <= 2'd2;
            end else if (ibus_cnt > 0) begin
                ibus_cnt <= ibus_cnt - 1'b1;
                if (ibus_cnt == 2'd1) begin
                    ibus_rm_data     <= ddr[ddr_idx(ibus_addr_q)];
                    ibus_rm_complete <= 1'b1;
                    ibus_rm_success  <= 1'b1;
                    ibus_rm_rdy      <= 1'b1;
                end
            end
        end
    end

    // D-bus memory responder (read & write, 2-cycle latency)
    reg [1:0]   dbus_rcnt = 0, dbus_wcnt = 0;
    reg [31:0]  dbus_addr_q = 0;
    reg [255:0] dbus_wdata_q = 0;
    integer     cbo_clean_seen = 0;
    integer     wb_count = 0;
    reg         in_phase_c = 1'b0;
    integer     coh_wb_during_phase_c = 0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbus_rm_rdy <= 1'b1; dbus_rm_complete <= 1'b0; dbus_rm_success <= 1'b0; dbus_rcnt <= 0;
            dbus_wm_rdy <= 1'b1; dbus_wm_complete <= 1'b0; dbus_wm_success <= 1'b0; dbus_wcnt <= 0;
        end else begin
            dbus_rm_complete <= 1'b0; dbus_rm_success <= 1'b0;
            dbus_wm_complete <= 1'b0; dbus_wm_success <= 1'b0;

            if (dbus_rcnt == 0 && dbus_wcnt == 0 && dbus_rm_vld) begin
                dbus_rm_rdy <= 1'b0;
                dbus_addr_q <= dbus_rm_addr;
                dbus_rcnt   <= 2'd2;
            end else if (dbus_rcnt > 0) begin
                dbus_rcnt <= dbus_rcnt - 1'b1;
                if (dbus_rcnt == 2'd1) begin
                    dbus_rm_data     <= ddr[ddr_idx(dbus_addr_q)];
                    dbus_rm_complete <= 1'b1;
                    dbus_rm_success  <= 1'b1;
                    dbus_rm_rdy      <= 1'b1;
                end
            end

            if (dbus_wcnt == 0 && dbus_rcnt == 0 && dbus_wm_vld) begin
                dbus_wm_rdy  <= 1'b0;
                dbus_addr_q  <= dbus_rm_addr;
                dbus_wdata_q <= dbus_wm_data;
                dbus_wcnt    <= 2'd2;
            end else if (dbus_wcnt > 0) begin
                dbus_wcnt <= dbus_wcnt - 1'b1;
                if (dbus_wcnt == 2'd1) begin
                    ddr[ddr_idx(dbus_addr_q)] <= dbus_wdata_q;
                    dbus_wm_complete <= 1'b1;
                    dbus_wm_success  <= 1'b1;
                    dbus_wm_rdy      <= 1'b1;
                    wb_count <= wb_count + 1;
                    if (in_phase_c && dbus_addr_q[31:5] == COH_ADDR[31:5])
                        coh_wb_during_phase_c <= coh_wb_during_phase_c + 1;
                end
            end
        end
    end

    // Track NPU invocation
    reg npu_seen = 1'b0;
    always @(posedge clk) begin
        if (rst_n && npu_start) npu_seen <= 1'b1;
    end

    // Base addresses for results & data
    localparam [31:0] RES_BASE     = 32'h6000_1000;
    localparam [31:0] COH_RES_BASE = 32'h6000_1800; // Phase C readback results
    localparam [31:0] DATA_A       = 32'h6000_2000; // set index = 0x100
    localparam [31:0] DATA_B       = 32'h6000_6000; // aliases DATA_A (16 KB stride: 512*32=0x4000)
    localparam [31:0] DATA_C       = 32'h6000_A000; // aliases DATA_A & DATA_B (forces eviction!)
    localparam [31:0] SMC_ADDR     = 32'h6000_3000; // self-modifying code target
    localparam [31:0] COH_ADDR     = 32'h6000_5000; // index = 0x280 (unaliased with all above)

    initial begin
        for (i = 0; i < DDR_LINES; i = i + 1) ddr[i] = 256'd0;
        // Load BootROM image
        $readmemh("/home/efs98010/fpga/llama2.fpga/Platform/build/boot/boot.hex",
                  dut.u_Frontend.m_ibus.m_bootrom.u_spbrom.mem);

        // Build self-checking RV32IM + Zicbom + fence.i + CUSTOM-0 program at 0x6000_0000
        pc_emit = 32'h6000_0000;

        // x20 = RES_BASE (0x6000_1000)
        emit(LUI(20, 20'h60001));

        // 1. ALU + back-to-back RAW/WAW forwarding
        emit(ADDI(1, 0, 12'd10));
        emit(ADDI(2, 1, 12'd25));   // RAW x1 -> x2 = 35
        emit(ADD (3, 1, 2));        // RAW x1,x2 -> x3 = 45
        emit(SUB (3, 3, 1));        // WAW x3 -> x3 = 35
        emit(ADDI(4, 3, 12'd7));    // x4 = 42
        emit(SW  (4, 12'd0, 20));   // RES[0] = 42

        // 2. RV32M: MUL, DIV, REM
        emit(ADDI(5, 0, 12'd13));
        emit(ADDI(6, 0, 12'd7));
        emit(MUL (7, 5, 6));        // x7 = 91
        emit(DIV (8, 7, 6));        // x8 = 13
        emit(REM (9, 7, 5));        // x9 = 0
        emit(SW  (7, 12'd4, 20));   // RES[1] = 91
        emit(SW  (8, 12'd8, 20));   // RES[2] = 13
        emit(SW  (9, 12'd12, 20));  // RES[3] = 0

        // 3. Taken & not-taken branches + loop sum 1..5 (=15)
        emit(ADDI(10, 0, 12'd0));   // sum = 0
        emit(ADDI(11, 0, 12'd1));   // i = 1
        emit(ADDI(12, 0, 12'd6));   // limit = 6
        // loop: (pc_emit)
        emit(ADD (10, 10, 11));     // sum += i
        emit(ADDI(11, 11, 12'd1));  // i++
        emit(BLT (11, 12, -13'd8)); // if i < 6 goto loop
        // Verify not-taken branch
        emit(BEQ (10, 0, 13'd8));   // NOT taken
        emit(ADDI(10, 10, 12'd100));// sum = 115
        emit(BGE (10, 12, 13'd8));  // TAKEN
        emit(ADDI(10, 10, 12'd999));// skipped!
        emit(SW  (10, 12'd16, 20)); // RES[4] = 115

        // 4. Nested JAL / RET (exercises RAS push/pop & jalr redirect!)
        emit(JAL (1, 21'd12));      // call func_outer (+12 bytes)
        emit(SW  (13, 12'd20, 20)); // RES[5] = 77 (return lands here)
        emit(JAL (0, 21'd28));      // skip functions (+28 bytes -> after func_inner)
        // func_outer: (+12)
        emit(ADDI(19, 1, 12'd0));   // save outer ra in x19
        emit(JAL (1, 21'd12));      // call func_inner
        emit(ADDI(1, 19, 12'd0));   // restore ra (WAW + forwarding to jalr!)
        emit(JALR(0, 1, 12'd0));    // ret to main
        // func_inner:
        emit(ADDI(13, 0, 12'd77));
        emit(JALR(0, 1, 12'd0));    // ret to outer

        // 5. D-cache hit, miss, load-use hazard, independent ALU, byte/half, misaligned
        emit(LUI (21, 20'h60002));  // DATA_A
        emit(ADDI(14, 0, 12'd55));
        emit(SW  (14, 12'd0, 21));  // miss store
        emit(LW  (15, 12'd0, 21));  // hit load
        emit(ADDI(16, 15, 12'd5));  // load-use hazard -> x16 = 60
        emit(SW  (16, 12'd24, 20)); // RES[6] = 60

        // Back-to-back stores + byte/half sign extension
        emit(ADDI(14, 0, -12'd5));  // 0xFFFF_FFFB
        emit(SB  (14, 12'd4, 21));
        emit(LB  (15, 12'd4, 21));  // -5
        emit(LBU (16, 12'd4, 21));  // 251
        emit(SW  (15, 12'd28, 20)); // RES[7] = -5 (0xFFFFFFFB)
        emit(SW  (16, 12'd32, 20)); // RES[8] = 251

        // 6. Conflicting-set dirty evictions (DATA_A, DATA_B, DATA_C share index 0x100)
        emit(LUI (22, 20'h60006));  // DATA_B
        emit(LUI (23, 20'h6000A));  // DATA_C
        emit(ADDI(14, 0, 12'h111));
        emit(ADDI(15, 0, 12'h222));
        emit(ADDI(16, 0, 12'h333));
        emit(SW  (14, 12'd0, 21));  // A = 0x111
        emit(SW  (15, 12'd0, 22));  // B = 0x222
        emit(SW  (16, 12'd0, 23));  // C = 0x333 (evicts A or B dirty!)
        emit(LW  (17, 12'd0, 21));  // reload A
        emit(LW  (18, 12'd0, 22));  // reload B
        emit(ADD (17, 17, 18));     // 0x111 + 0x222 = 0x333
        emit(SW  (17, 12'd36, 20)); // RES[9] = 0x333

        // 7. mcycle monotonicity
        emit(CSRRS(14, 12'hb00, 0)); // t0 = mcycle
        emit(ADDI(0, 0, 0));
        emit(ADDI(0, 0, 0));
        emit(ADDI(0, 0, 0));
        emit(CSRRS(15, 12'hb00, 0)); // t1 = mcycle
        emit(SUB (16, 15, 14));      // delta > 0
        emit(SW  (16, 12'd40, 20));  // RES[10] = delta (> 0)

        // 8. Zicbom cbo.clean + cbo.inval
        emit(LUI (24, 20'h60004));
        emit(ADDI(14, 0, 12'h5A5));
        emit(SW  (14, 12'd0, 24));   // dirty in D-cache
        emit(CBO_CLEAN(24));         // writes 0x5A5 out to DDR
        emit(CBO_INVAL(24));         // invalidates line in D-cache
        emit(LW  (15, 12'd0, 24));   // reloads 0x5A5 from DDR!
        emit(SW  (15, 12'd44, 20));  // RES[11] = 0x5A5

        // 9. CUSTOM-0 NPU calls
        emit(ADDI(14, 0, 12'd100));
        emit(ADDI(15, 0, 12'd23));
        emit(CUSTOM0(7'd5, 15, 14, 3'd0, 16)); // x16 = 100 + 23 + 5 = 128
        emit(SW  (16, 12'd48, 20));            // RES[12] = 128
        emit(CUSTOM0(7'd64, 0, 0, 3'd7, 17));  // x17 = 0x4E05_0000
        emit(SW  (17, 12'd52, 20));            // RES[13] = 0x4E05_0000

        // 10. Self-modifying code + fence.i
        // Write `ADDI x25, x0, 0x321; JALR x0, x1, 0` at SMC_ADDR (0x6000_3000)
        emit(LUI (26, 20'h60003));
        emit(LUI (14, 20'h32101));
        emit(ADDI(14, 14, -12'd877));          // 0x3210_0C93 = addi x25, x0, 0x321
        emit(SW  (14, 12'd0, 26));
        emit(LUI (14, 20'h00008));
        emit(ADDI(14, 14, 12'h067));           // 0x0000_8067 = jalr x0, x1, 0
        emit(SW  (14, 12'd4, 26));
        emit(FENCE_I(0));
        emit(JALR(1, 26, 12'd0));              // call SMC_ADDR!
        emit(SW  (25, 12'd56, 20));            // RES[14] = 0x321

        // 11. Dirty writes for Mid-Run CPU Reset D-Cache Coherency Test (Phase A)
        // Leave 0xDEAD_BEEF / 0x1122_3344 dirty in D-cache at COH_ADDR (never cleaned/evicted!)
        emit(LUI (28, 20'h60005));              // COH_ADDR = 0x6000_5000
        emit(LUI (14, 20'hDEADC));
        emit(ADDI(14, 14, -12'd273));           // 0xDEADC000 - 0x111 = 0xDEAD_BEEF
        emit(SW  (14, 12'd0, 28));
        emit(LUI (14, 20'h11223));
        emit(ADDI(14, 14, 12'h344));            // 0x1122_3344
        emit(SW  (14, 12'd4, 28));

        // 12. Done sentinel: RES[15] = 0xCAFE_BABE, then spin
        emit(LUI (14, 20'hCAFE0 + 20'h0000C)); // 0xCAFE_C000
        emit(ADDI(14, 14, -12'd1346));         // 0xCAFE_C000 - 0x542 = 0xCAFE_BABE
        emit(SW  (14, 12'd60, 20));            // RES[15] = 0xCAFE_BABE
        emit(CBO_CLEAN(20));                   // flush RES[0..7] line
        emit(ADDI(27, 20, 12'd32));
        emit(CBO_CLEAN(27));                   // flush RES[8..15] line
        // Spin forever
        emit(JAL (0, 21'd0));

        // Reset sequence
        rst_n = 1'b0;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;

        // Wait up to 5,000 cycles for sentinel RES[15] == 0xCAFE_BABE
        begin : wait_done
            integer cyc;
            for (cyc = 0; cyc < 5000; cyc = cyc + 1) begin
                @(posedge clk);
                if (cyc % 500 == 0)
                    $display("  [cyc %0d] fetch_pc=0x%08x ibus_req=%b ibus_addr=0x%08x dbus_rm=%b dbus_wm=%b dbus_addr=0x%08x uart_tx=%0d",
                             cyc, dut.u_Frontend.m_fetch_ctrl.pc_reg, ibus_req_rm, ibus_rm_addr,
                             dbus_rm_vld, dbus_wm_vld, dbus_rm_addr, uart_tx_cnt);
                if (get_word(RES_BASE + 60) == 32'hCAFE_BABE) begin
                    $display(">> [TB] Sentinel observed at cycle %0d!", cyc);
                    disable wait_done;
                end
            end
            $display("FAIL: Timed out waiting for sentinel! Got RES[15]=0x%08x (uart_tx_cnt=%0d)",
                     get_word(RES_BASE + 60), uart_tx_cnt);
            errors = errors + 1;
        end

        // Give a few cycles for second CBO_CLEAN to settle
        repeat (50) @(posedge clk);

        // Verify BootROM SYNC UART output
        if (uart_tx_cnt < 4 ||
            uart_tx_log[0] != "S" || uart_tx_log[1] != "Y" ||
            uart_tx_log[2] != "N" || uart_tx_log[3] != "C") begin
            $display("FAIL: BootROM SYNC mismatch (cnt=%0d: %c%c%c%c)",
                     uart_tx_cnt, uart_tx_log[0], uart_tx_log[1], uart_tx_log[2], uart_tx_log[3]);
            errors = errors + 1;
        end else begin
            $display("PASS: BootROM printed SYNC and jumped to DDR after 'D'");
        end

        // Verify all results
        check_eq("RES[0]  ALU+RAW/WAW",     get_word(RES_BASE +  0), 32'd42);
        check_eq("RES[1]  MUL",             get_word(RES_BASE +  4), 32'd91);
        check_eq("RES[2]  DIV",             get_word(RES_BASE +  8), 32'd13);
        check_eq("RES[3]  REM",             get_word(RES_BASE + 12), 32'd0);
        check_eq("RES[4]  Branches+Loop",   get_word(RES_BASE + 16), 32'd115);
        check_eq("RES[5]  Nested JAL/RET",  get_word(RES_BASE + 20), 32'd77);
        check_eq("RES[6]  Cache+LoadUse",   get_word(RES_BASE + 24), 32'd60);
        check_eq("RES[7]  SB/LB sign-ext",  get_word(RES_BASE + 28), 32'hFFFF_FFFB);
        check_eq("RES[8]  LBU zero-ext",    get_word(RES_BASE + 32), 32'd251);
        check_eq("RES[9]  Dirty eviction",  get_word(RES_BASE + 36), 32'h0000_0333);
        if (get_word(RES_BASE + 40) == 0 || get_word(RES_BASE + 40) > 1000) begin
            $display("FAIL: RES[10] mcycle delta out of range: %0d", get_word(RES_BASE + 40));
            errors = errors + 1;
        end else begin
            $display("PASS: RES[10] mcycle delta = %0d", get_word(RES_BASE + 40));
        end
        check_eq("RES[11] cbo.clean+inval", get_word(RES_BASE + 44), 32'h0000_05A5);
        check_eq("RES[12] CUSTOM-0 add",    get_word(RES_BASE + 48), 32'd128);
        check_eq("RES[13] CUSTOM-0 ver",    get_word(RES_BASE + 52), 32'h4E05_0420);
        check_eq("RES[14] SMC+fence.i",     get_word(RES_BASE + 56), 32'h0000_0321);
        check_eq("DDR[0x60004000] cleaned", get_word(32'h6000_4000), 32'h0000_05A5);

        if (!npu_seen) begin
            $display("FAIL: NPU start was never asserted");
            errors = errors + 1;
        end
        $display(">> [TB] D-cache writebacks observed (Phase A): %0d", wb_count);

        // =====================================================================
        // Mid-Run CPU Reset D-Cache Coherency Test
        // =====================================================================
        $display(">> [TB] Starting Mid-Run CPU Reset D-Cache Coherency Test...");

        // Confirm Phase A left COH_ADDR dirty in D-cache and NOT written back to DDR
        if (get_word(COH_ADDR + 0) === 32'hDEAD_BEEF || get_word(COH_ADDR + 4) === 32'h1122_3344) begin
            $display("FAIL: Phase A COH_ADDR was unexpectedly evicted to DDR before reset (got %08x, %08x)",
                     get_word(COH_ADDR + 0), get_word(COH_ADDR + 4));
            errors = errors + 1;
        end else begin
            $display("PASS: Phase A DDR[COH_ADDR] does not yet have dirty data (0x%08x, 0x%08x)",
                     get_word(COH_ADDR + 0), get_word(COH_ADDR + 4));
        end
        if (!((dut.u_Backend.m_dcache.way0.vld_arr.ram[COH_ADDR[13:5]] &&
               dut.u_Backend.m_dcache.way0.dty_arr.ram[COH_ADDR[13:5]]) ||
              (dut.u_Backend.m_dcache.way1.vld_arr.ram[COH_ADDR[13:5]] &&
               dut.u_Backend.m_dcache.way1.dty_arr.ram[COH_ADDR[13:5]]))) begin
            $display("FAIL: Phase A COH_ADDR line (idx=0x%03x) is not valid+dirty in dcache_pro!",
                     COH_ADDR[13:5]);
            errors = errors + 1;
        end else begin
            $display("PASS: Phase A COH_ADDR line (idx=0x%03x) is valid+dirty in dcache_pro",
                     COH_ADDR[13:5]);
        end

        // Phase B: Assert rst_n = 0, overwrite DDR[COH_ADDR] (simulating JTAG-AXI upload),
        // load Phase C program at 0x6000_0000, release rst_n; RST_CLEAR walks all 512 sets.
        rst_n = 1'b0;
        repeat (10) @(posedge clk);

        if (dut.u_Backend.m_dcache.cs !== dut.u_Backend.m_dcache.RST_CLEAR) begin
            $display("FAIL: dcache_pro did not enter RST_CLEAR on !rst_n!");
            errors = errors + 1;
        end else begin
            $display("PASS: Phase B dcache_pro entered RST_CLEAR on !rst_n");
        end

        // Directly overwrite COH_ADDR in DDR while CPU is in reset
        put_word(COH_ADDR + 0, 32'hCAFE_BABE);
        put_word(COH_ADDR + 4, 32'h5566_7788);
        put_word(COH_RES_BASE + 0, 32'd0);
        put_word(COH_RES_BASE + 4, 32'd0);
        put_word(COH_RES_BASE + 8, 32'd0);

        // Emit Phase C program at 0x6000_0000
        pc_emit = 32'h6000_0000;
        emit(FENCE_I(0));                   // identical to crt0.s!
        emit(LUI (28, 20'h60005));          // COH_ADDR = 0x6000_5000
        emit(LUI (20, 20'h60002));
        emit(ADDI(20, 20, -12'd2048));      // COH_RES_BASE = 0x6000_1800
        emit(LW  (14, 12'd0, 28));          // read COH_ADDR[0] (expect 0xCAFE_BABE)
        emit(LW  (15, 12'd4, 28));          // read COH_ADDR[1] (expect 0x5566_7788)
        emit(SW  (14, 12'd0, 20));          // COH_RES[0]
        emit(SW  (15, 12'd4, 20));          // COH_RES[1]
        emit(LUI (16, 20'h600DF));
        emit(ADDI(16, 16, 12'h00D));        // 0x600D_F00D
        emit(SW  (16, 12'd8, 20));          // COH_RES[2] = done sentinel
        emit(CBO_CLEAN(20));                // flush COH_RES line
        emit(JAL (0, 21'd0));               // spin forever

        in_phase_c = 1'b1;
        coh_wb_during_phase_c = 0;
        @(posedge clk);
        rst_n = 1'b1;

        // Phase C: wait for sentinel COH_RES[2] == 0x600D_F00D
        begin : wait_phase_c
            integer cyc;
            for (cyc = 0; cyc < 5000; cyc = cyc + 1) begin
                @(posedge clk);
                if (get_word(COH_RES_BASE + 8) == 32'h600D_F00D) begin
                    $display(">> [TB] Phase C sentinel observed at cycle %0d!", cyc);
                    disable wait_phase_c;
                end
            end
            $display("FAIL: Phase C timed out waiting for sentinel! Got COH_RES[2]=0x%08x (uart_tx_cnt=%0d)",
                     get_word(COH_RES_BASE + 8), uart_tx_cnt);
            errors = errors + 1;
        end

        repeat (20) @(posedge clk);

        if (coh_wb_during_phase_c != 0) begin
            $display("FAIL: Phase C wrote back COH_ADDR %0d time(s) after reset!", coh_wb_during_phase_c);
            errors = errors + 1;
        end else begin
            $display("PASS: Phase C fence.i did NOT write back stale COH_ADDR line");
        end
        check_eq("Phase C DDR[COH_ADDR+0]",   get_word(COH_ADDR + 0),     32'hCAFE_BABE);
        check_eq("Phase C DDR[COH_ADDR+4]",   get_word(COH_ADDR + 4),     32'h5566_7788);
        check_eq("Phase C CPU read[0]",       get_word(COH_RES_BASE + 0), 32'hCAFE_BABE);
        check_eq("Phase C CPU read[1]",       get_word(COH_RES_BASE + 4), 32'h5566_7788);

        if (errors == 0)
            $display("ALL CPU SMOKE TESTS PASSED!");
        else
            $display("CPU SMOKE TEST FAILED with %0d error(s).", errors);
        $finish;
    end

    task check_eq(input [255:0] label, input [31:0] got, input [31:0] exp);
        begin
            if (got !== exp) begin
                $display("FAIL: %0s got=0x%08x exp=0x%08x", label, got, exp);
                errors = errors + 1;
            end else begin
                $display("PASS: %0s = 0x%08x", label, got);
            end
        end
    endtask
endmodule
