`timescale 1ns / 1ps

module cpu_smoke_tb;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #3.333 clk = ~clk; // ~150 MHz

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
    // plus two small windows at 0x6800_0000 and 0x6C00_0000 (512 B each) to
    // verify full 256 MiB I-cache tag coverage (pc[27:26]).
    localparam DDR_LINES    = 8192;
    localparam HI_DDR_LINES = 32;
    reg [255:0] ddr    [0:DDR_LINES-1];
    reg [255:0] hi_ddr [0:HI_DDR_LINES-1];

    function [255:0] mem_read_line(input [31:0] addr);
        begin
            if (addr[31:20] == 12'h680)
                mem_read_line = hi_ddr[{1'b0, addr[8:5]}];
            else if (addr[31:20] == 12'h6C0)
                mem_read_line = hi_ddr[{1'b1, addr[8:5]}];
            else
                mem_read_line = ddr[addr[17:5]];
        end
    endfunction

    task mem_write_line(input [31:0] addr, input [255:0] data);
        begin
            if (addr[31:20] == 12'h680)
                hi_ddr[{1'b0, addr[8:5]}] <= data;
            else if (addr[31:20] == 12'h6C0)
                hi_ddr[{1'b1, addr[8:5]}] <= data;
            else
                ddr[addr[17:5]] <= data;
        end
    endtask

    task put_word(input [31:0] addr, input [31:0] val);
        begin
            if (addr[31:20] == 12'h680)
                hi_ddr[{1'b0, addr[8:5]}][addr[4:2]*32 +: 32] = val;
            else if (addr[31:20] == 12'h6C0)
                hi_ddr[{1'b1, addr[8:5]}][addr[4:2]*32 +: 32] = val;
            else
                ddr[addr[17:5]][addr[4:2]*32 +: 32] = val;
        end
    endtask

    function [31:0] get_word(input [31:0] addr);
        begin
            if (addr[31:20] == 12'h680)
                get_word = hi_ddr[{1'b0, addr[8:5]}][addr[4:2]*32 +: 32];
            else if (addr[31:20] == 12'h6C0)
                get_word = hi_ddr[{1'b1, addr[8:5]}][addr[4:2]*32 +: 32];
            else
                get_word = ddr[addr[17:5]][addr[4:2]*32 +: 32];
        end
    endfunction

    // Mirror CPU's D-cache set hashing for Phase A coherency check
    function [8:0] data_set(input [8:0] index, input [8:0] region);
        data_set = index ^ {region[1:0], region[8:2]};
    endfunction

    // RV32IM + Zicbom + Zifencei + CUSTOM-0 instruction encoders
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
    function [31:0] SLLI(input [4:0] rd, input [4:0] rs1, input [4:0] shamt);
        SLLI = {7'b0000000, shamt, rs1, 3'b001, rd, 7'b0010011};
    endfunction
    function [31:0] SRLI(input [4:0] rd, input [4:0] rs1, input [4:0] shamt);
        SRLI = {7'b0000000, shamt, rs1, 3'b101, rd, 7'b0010011};
    endfunction
    function [31:0] SRAI(input [4:0] rd, input [4:0] rs1, input [4:0] shamt);
        SRAI = {7'b0100000, shamt, rs1, 3'b101, rd, 7'b0010011};
    endfunction
    function [31:0] LUI(input [4:0] rd, input [19:0] imm20);
        LUI = U_TYPE(imm20, rd, 7'b0110111);
    endfunction
    function [31:0] AUIPC(input [4:0] rd, input [19:0] imm20);
        AUIPC = U_TYPE(imm20, rd, 7'b0010111);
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
    function [31:0] MULH(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        MULH = R_TYPE(7'b0000001, rs2, rs1, 3'b001, rd, 7'b0110011);
    endfunction
    function [31:0] MULHSU(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        MULHSU = R_TYPE(7'b0000001, rs2, rs1, 3'b010, rd, 7'b0110011);
    endfunction
    function [31:0] MULHU(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        MULHU = R_TYPE(7'b0000001, rs2, rs1, 3'b011, rd, 7'b0110011);
    endfunction
    function [31:0] DIV(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        DIV = R_TYPE(7'b0000001, rs2, rs1, 3'b100, rd, 7'b0110011);
    endfunction
    function [31:0] DIVU(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        DIVU = R_TYPE(7'b0000001, rs2, rs1, 3'b101, rd, 7'b0110011);
    endfunction
    function [31:0] REM(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        REM = R_TYPE(7'b0000001, rs2, rs1, 3'b110, rd, 7'b0110011);
    endfunction
    function [31:0] REMU(input [4:0] rd, input [4:0] rs1, input [4:0] rs2);
        REMU = R_TYPE(7'b0000001, rs2, rs1, 3'b111, rd, 7'b0110011);
    endfunction
    function [31:0] LW(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LW = I_TYPE(imm, rs1, 3'b010, rd, 7'b0000011);
    endfunction
    function [31:0] LH(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LH = I_TYPE(imm, rs1, 3'b001, rd, 7'b0000011);
    endfunction
    function [31:0] LHU(input [4:0] rd, input signed [11:0] imm, input [4:0] rs1);
        LHU = I_TYPE(imm, rs1, 3'b101, rd, 7'b0000011);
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
    function [31:0] CBO_INVAL(input [4:0] rs1);
        CBO_INVAL = {12'h000, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] CBO_CLEAN(input [4:0] rs1);
        CBO_CLEAN = {12'h001, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] CBO_FLUSH(input [4:0] rs1);
        CBO_FLUSH = {12'h002, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] CBO_ZERO(input [4:0] rs1);
        CBO_ZERO = {12'h004, rs1, 3'b010, 5'd0, 7'b0001111};
    endfunction
    function [31:0] FENCE_RW(input [31:0] dummy);
        FENCE_RW = (dummy & 32'd0) | 32'h0330_000F;
    endfunction
    function [31:0] FENCE_I(input [31:0] dummy);
        FENCE_I = (dummy & 32'd0) | 32'h0000_100F;
    endfunction
    function [31:0] CUSTOM0(input [6:0] f7, input [4:0] rs2, input [4:0] rs1, input [2:0] f3, input [4:0] rd);
        CUSTOM0 = R_TYPE(f7, rs2, rs1, f3, rd, 7'b0001011);
    endfunction

    // Emit program into DDR
    reg [31:0] pc_emit;
    task emit(input [31:0] insn);
        begin
            put_word(pc_emit, insn);
            pc_emit = pc_emit + 4;
        end
    endtask

    task emit_li(input [4:0] rd, input [31:0] val);
        reg [19:0] hi;
        reg signed [11:0] lo;
        begin
            lo = val[11:0];
            hi = val[31:12] + {19'd0, val[11]};
            emit(LUI(rd, hi));
            if (lo != 12'sd0) emit(ADDI(rd, rd, lo));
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
            if (m_axi_lite_bvalid && m_axi_lite_bready)
                m_axi_lite_bvalid <= 1'b0;
            if (m_axi_lite_awvalid && m_axi_lite_wvalid && !m_axi_lite_bvalid) begin
                m_axi_lite_bvalid <= 1'b1;
                if (m_axi_lite_awaddr == 32'h4000_5004) begin
                    uart_tx_log[uart_tx_cnt] <= m_axi_lite_wdata[7:0];
                    uart_tx_cnt <= uart_tx_cnt + 1;
                end
            end

            if (m_axi_lite_rvalid && m_axi_lite_rready)
                m_axi_lite_rvalid <= 1'b0;
            if (m_axi_lite_arvalid && !m_axi_lite_rvalid) begin
                m_axi_lite_rvalid <= 1'b1;
                if (m_axi_lite_araddr == 32'h4000_5008) begin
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
                    ibus_rm_data     <= mem_read_line(ibus_addr_q);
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
                    dbus_rm_data     <= mem_read_line(dbus_addr_q);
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
                    mem_write_line(dbus_addr_q, dbus_wdata_q);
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
    localparam [31:0] RES2_BASE    = 32'h6000_1400; // Extended RV32M/unaligned/Zicbom/256MiB results
    localparam [31:0] COH_RES_BASE = 32'h6000_1800; // Phase C readback results
    // Under CPU's XOR data_set(addr[13:5], addr[22:14]):
    //   0x6000_2000 -> 0x100 ^ 0x000 = 0x100
    //   0x6001_2020 -> 0x101 ^ 0x001 = 0x100 (true conflict!)
    //   0x6002_2040 -> 0x102 ^ 0x002 = 0x100 (true conflict!)
    localparam [31:0] DATA_A       = 32'h6000_2000;
    localparam [31:0] DATA_B       = 32'h6001_2020;
    localparam [31:0] DATA_C       = 32'h6002_2040;
    localparam [31:0] SMC_ADDR     = 32'h6000_3000; // self-modifying code target
    localparam [31:0] FLUSH_ADDR   = 32'h6000_4400; // cbo.flush target
    localparam [31:0] ZERO_ADDR    = 32'h6000_4800; // cbo.zero target
    localparam [31:0] FENCE_ADDR   = 32'h6000_4C00; // fence rw,rw target
    localparam [31:0] UNALIGN_ADDR = 32'h6000_7000; // unaligned & cross-line load/store target
    localparam [31:0] COH_ADDR     = 32'h6000_5000; // mid-run reset coherency line
    localparam [31:0] HI_CODE_68   = 32'h6800_0000; // upper 128 MiB (bit 27 = 1, bit 26 = 0)
    localparam [31:0] HI_CODE_6C   = 32'h6C00_0000; // upper 128 MiB (bit 27 = 1, bit 26 = 1)

    reg [8:0] coh_set;

    initial begin
        for (i = 0; i < DDR_LINES; i = i + 1) ddr[i] = 256'd0;
        for (i = 0; i < HI_DDR_LINES; i = i + 1) hi_ddr[i] = 256'd0;
        // Pre-populate ZERO_ADDR with non-zero pattern to verify cbo.zero clears all 8 words
        for (i = 0; i < 8; i = i + 1) put_word(ZERO_ADDR + i*4, 32'hA5A5_0000 + i);
        // Load BootROM image
        $readmemh("/home/efs98010/fpga/llama2.fpga/Platform/build/boot/boot.hex",
                  dut.rom.u_spbrom.mem);

        // Build upper-half 256 MiB I-cache test routines
        // 0x6C00_0000: x29 = 0x567; ret
        pc_emit = HI_CODE_6C;
        emit(ADDI(29, 0, 12'h567));
        emit(JALR(0, 1, 12'd0));

        // 0x6800_0000: save ra in x30; x28 = 0x123; call 0x6C00_0000; ret to x30
        pc_emit = HI_CODE_68;
        emit(ADDI(30, 1, 12'd0));
        emit(ADDI(28, 0, 12'h123));
        emit_li(1, HI_CODE_6C);
        emit(JALR(1, 1, 12'd0));
        emit(JALR(0, 30, 12'd0));

        // Build main self-checking program at 0x6000_0000
        pc_emit = 32'h6000_0000;

        // x20 = RES_BASE (0x6000_1000)
        emit_li(20, RES_BASE);

        // 1. ALU + back-to-back RAW/WAW
        emit(ADDI(1, 0, 12'd10));
        emit(ADDI(2, 1, 12'd25));   // x2 = 35
        emit(ADD (3, 1, 2));        // x3 = 45
        emit(SUB (3, 3, 1));        // x3 = 35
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
        emit(ADD (10, 10, 11));     // sum += i
        emit(ADDI(11, 11, 12'd1));  // i++
        emit(BLT (11, 12, -13'd8)); // if i < 6 goto loop
        emit(BEQ (10, 0, 13'd8));   // NOT taken
        emit(ADDI(10, 10, 12'd100));// sum = 115
        emit(BGE (10, 12, 13'd8));  // TAKEN
        emit(ADDI(10, 10, 12'd999));// skipped
        emit(SW  (10, 12'd16, 20)); // RES[4] = 115

        // 4. Nested JAL / RET
        emit(JAL (1, 21'd12));      // call func_outer
        emit(SW  (13, 12'd20, 20)); // RES[5] = 77
        emit(JAL (0, 21'd28));      // skip functions
        emit(ADDI(19, 1, 12'd0));   // func_outer
        emit(JAL (1, 21'd12));      // call func_inner
        emit(ADDI(1, 19, 12'd0));
        emit(JALR(0, 1, 12'd0));
        emit(ADDI(13, 0, 12'd77));  // func_inner
        emit(JALR(0, 1, 12'd0));

        // 5. D-cache hit, miss, load-use, byte sign/zero extension
        emit_li(21, DATA_A);
        emit(ADDI(14, 0, 12'd55));
        emit(SW  (14, 12'd0, 21));
        emit(LW  (15, 12'd0, 21));
        emit(ADDI(16, 15, 12'd5));
        emit(SW  (16, 12'd24, 20)); // RES[6] = 60

        emit(ADDI(14, 0, -12'd5));
        emit(SB  (14, 12'd4, 21));
        emit(LB  (15, 12'd4, 21));  // -5
        emit(LBU (16, 12'd4, 21));  // 251
        emit(SW  (15, 12'd28, 20)); // RES[7] = 0xFFFF_FFFB
        emit(SW  (16, 12'd32, 20)); // RES[8] = 251

        // 6. Conflicting-set dirty evictions (DATA_A, DATA_B, DATA_C all hash to dset 0x100)
        emit_li(22, DATA_B);
        emit_li(23, DATA_C);
        emit(ADDI(14, 0, 12'h111));
        emit(ADDI(15, 0, 12'h222));
        emit(ADDI(16, 0, 12'h333));
        emit(SW  (14, 12'd0, 21));  // A = 0x111
        emit(SW  (15, 12'd0, 22));  // B = 0x222 (evicts A dirty!)
        emit(SW  (16, 12'd0, 23));  // C = 0x333 (evicts B dirty!)
        emit(LW  (17, 12'd0, 21));  // reload A
        emit(LW  (18, 12'd0, 22));  // reload B
        emit(ADD (17, 17, 18));     // 0x111 + 0x222 = 0x333
        emit(SW  (17, 12'd36, 20)); // RES[9] = 0x333

        // 7. mcycle monotonicity + mcycleh read
        emit(CSRRS(14, 12'hb00, 0));
        emit(ADDI(0, 0, 0));
        emit(ADDI(0, 0, 0));
        emit(ADDI(0, 0, 0));
        emit(CSRRS(15, 12'hb00, 0));
        emit(SUB (16, 15, 14));
        emit(SW  (16, 12'd40, 20)); // RES[10] = delta (> 0)

        // 8. Zicbom cbo.clean + cbo.inval
        emit_li(24, 32'h6000_4000);
        emit(ADDI(14, 0, 12'h5A5));
        emit(SW  (14, 12'd0, 24));
        emit(CBO_CLEAN(24));
        emit(CBO_INVAL(24));
        emit(LW  (15, 12'd0, 24));
        emit(SW  (15, 12'd44, 20)); // RES[11] = 0x5A5

        // 9. CUSTOM-0 NPU calls
        emit(ADDI(14, 0, 12'd100));
        emit(ADDI(15, 0, 12'd23));
        emit(CUSTOM0(7'd5, 15, 14, 3'd0, 16));
        emit(SW  (16, 12'd48, 20)); // RES[12] = 128
        emit(CUSTOM0(7'd64, 0, 0, 3'd7, 17));
        emit(SW  (17, 12'd52, 20)); // RES[13] = 0x4E08_0880

        // 10. Self-modifying code + fence.i
        emit_li(26, SMC_ADDR);
        emit_li(14, 32'h3210_0C93); // addi x25, x0, 0x321
        emit(SW  (14, 12'd0, 26));
        emit_li(14, 32'h0000_8067); // jalr x0, x1, 0
        emit(SW  (14, 12'd4, 26));
        emit(FENCE_I(0));
        emit(JALR(1, 26, 12'd0));
        emit(SW  (25, 12'd56, 20)); // RES[14] = 0x321

        // ---------------------------------------------------------------------
        // Extended checks written to RES2_BASE (0x6000_1400)
        // ---------------------------------------------------------------------
        emit_li(20, RES2_BASE);

        // 11. Full RV32M edge cases
        emit(ADDI  (14, 0, -12'd2));
        emit(ADDI  (15, 0, 12'd3));
        emit(MULH  (16, 14, 15));          // -1
        emit(SW    (16, 12'd0, 20));       // RES2[0] = 0xFFFF_FFFF

        emit_li(14, 32'h8000_0000);        // INT_MIN
        emit(ADDI  (15, 0, -12'd1));       // 0xFFFF_FFFF
        emit(MULHSU(16, 14, 15));          // 0x8000_0000
        emit(SW    (16, 12'd4, 20));       // RES2[1] = 0x8000_0000

        emit(MULHU (16, 15, 15));          // (2^32-1)^2 high = 0xFFFF_FFFE
        emit(SW    (16, 12'd8, 20));       // RES2[2] = 0xFFFF_FFFE

        emit(DIV   (16, 14, 15));          // INT_MIN / -1 = INT_MIN
        emit(SW    (16, 12'd12, 20));      // RES2[3] = 0x8000_0000

        emit(REM   (16, 14, 15));          // INT_MIN % -1 = 0
        emit(SW    (16, 12'd16, 20));      // RES2[4] = 0

        emit(DIV   (16, 14, 0));           // div by 0 = -1
        emit(SW    (16, 12'd20, 20));      // RES2[5] = 0xFFFF_FFFF

        emit(REM   (16, 14, 0));           // rem by 0 = INT_MIN
        emit(SW    (16, 12'd24, 20));      // RES2[6] = 0x8000_0000

        emit(DIVU  (16, 14, 0));           // divu by 0 = -1
        emit(SW    (16, 12'd28, 20));      // RES2[7] = 0xFFFF_FFFF

        emit(REMU  (16, 14, 0));           // remu by 0 = INT_MIN
        emit(SW    (16, 12'd32, 20));      // RES2[8] = 0x8000_0000

        emit(MULH  (16, 0, 15));           // 0 * -1 high = 0
        emit(SW    (16, 12'd36, 20));      // RES2[9] = 0

        emit(ADDI  (15, 0, 12'd2));
        emit(MULH  (16, 14, 15));          // INT_MIN * 2 high = -1
        emit(SW    (16, 12'd40, 20));      // RES2[10] = 0xFFFF_FFFF

        // 12. High-bit barrel shifts (upper shift stage in RETIRE)
        emit_li(14, 32'h8000_0003);
        emit(SLLI  (16, 14, 5'd19));       // 0x0018_0000
        emit(SW    (16, 12'd44, 20));      // RES2[11] = 0x0018_0000
        emit(SRLI  (16, 14, 5'd21));       // 0x0000_0400
        emit(SW    (16, 12'd48, 20));      // RES2[12] = 0x0000_0400
        emit(SRAI  (16, 14, 5'd23));       // 0xFFFF_FF00
        emit(SW    (16, 12'd52, 20));      // RES2[13] = 0xFFFF_FF00

        // 13. Unaligned loads/stores INCLUDING cross-cache-line boundary (offset 0x1E / 0x1F)
        emit_li(21, UNALIGN_ADDR);
        emit_li(14, 32'h1234_5678);
        emit(SW    (14, 12'd30, 21));      // spans bytes 30,31 of line 0 and 0,1 of line 1!
        emit(LW    (16, 12'd30, 21));      // 0x1234_5678
        emit(SW    (16, 12'd56, 20));      // RES2[14] = 0x1234_5678
        emit(LH    (16, 12'd31, 21));      // bytes {0x34, 0x56} = 0x3456
        emit(SW    (16, 12'd60, 20));      // RES2[15] = 0x0000_3456
        emit_li(14, 32'h0000_FEDC);
        emit(SH    (14, 12'd1, 21));       // word-internal unaligned halfword
        emit(LH    (16, 12'd1, 21));       // sign-ext 0xFFFF_FEDC
        emit(LHU   (17, 12'd1, 21));       // zero-ext 0x0000_FEDC
        emit(SW    (16, 12'd64, 20));      // RES2[16] = 0xFFFF_FEDC
        emit(SW    (17, 12'd68, 20));      // RES2[17] = 0x0000_FEDC

        // 14. cbo.flush writes dirty back & invalidates
        emit_li(24, FLUSH_ADDR);
        emit_li(14, 32'hF1A5_0011);
        emit(SW    (14, 12'd0, 24));
        emit(CBO_FLUSH(24));

        // 15. cbo.zero zeroes entire 32-byte line (pre-filled with 0xA5A5_000x)
        emit_li(24, ZERO_ADDR);
        emit(CBO_ZERO(24));
        emit(CBO_CLEAN(24));

        // 16. fence rw,rw writes dirty D-cache line to DDR without cbo.clean
        emit_li(24, FENCE_ADDR);
        emit_li(14, 32'hFE4C_E001);
        emit(SW    (14, 12'd0, 24));
        emit(FENCE_RW(0));

        // 17. mcycleh read
        emit(CSRRS (16, 12'hb80, 0));
        emit(SW    (16, 12'd72, 20));      // RES2[18] = 0

        // 18. Full 256 MiB I-cache execution: call 0x6800_0000 -> calls 0x6C00_0000
        emit_li(1, HI_CODE_68);
        emit(JALR  (1, 1, 12'd0));
        emit(ADD   (16, 28, 29));          // 0x123 + 0x567 = 0x68A
        emit(SW    (16, 12'd76, 20));      // RES2[19] = 0x68A

        // ---------------------------------------------------------------------
        // 18b. Phase 2 tests: DSP MUL corners, RAW forwarding hazards,
        //      I-cache miss after RETIRE writeback, and aligned CPI probes.
        //      Stored at RES2[20..41] (offsets 80..164).
        // ---------------------------------------------------------------------
        // DSP multiply corner cases
        emit(ADDI  (14, 0, -12'd1));       // 0xFFFF_FFFF (-1)
        emit(MUL   (16, 14, 14));          // (-1)*(-1) low = 1
        emit(MULH  (17, 14, 14));          // (-1)*(-1) high = 0
        emit(MULHSU(18, 14, 14));          // (-1)*(2^32-1) high = -1
        emit(SW    (16, 12'd80, 20));      // RES2[20] = 1
        emit(SW    (17, 12'd84, 20));      // RES2[21] = 0
        emit(SW    (18, 12'd88, 20));      // RES2[22] = 0xFFFF_FFFF

        emit_li(14, 32'h8000_0000);        // INT_MIN
        emit(MUL   (16, 14, 14));          // INT_MIN^2 low = 0
        emit(MULH  (17, 14, 14));          // INT_MIN^2 high = 0x4000_0000
        emit(MULHU (18, 14, 14));          // (2^31)^2 high = 0x4000_0000
        emit(SW    (16, 12'd92, 20));      // RES2[23] = 0
        emit(SW    (17, 12'd96, 20));      // RES2[24] = 0x4000_0000
        emit(SW    (18, 12'd100, 20));     // RES2[25] = 0x4000_0000

        emit_li(15, 32'h7FFF_FFFF);        // INT_MAX
        emit(MULH  (16, 14, 15));          // INT_MIN * INT_MAX high = 0xC000_0000
        emit(MULHSU(17, 14, 15));          // INT_MIN * INT_MAX high = 0xC000_0000
        emit(SW    (16, 12'd104, 20));     // RES2[26] = 0xC000_0000
        emit(SW    (17, 12'd108, 20));     // RES2[27] = 0xC000_0000

        emit(ADDI  (14, 0, -12'd2));       // -2
        emit_li(15, 32'h8000_0001);        // 2^31 + 1 (MSB set unsigned)
        emit(MULHSU(16, 14, 15));          // -2 * (2^31+1) = -2^32 - 2 -> high = 0xFFFF_FFFE
        emit(SW    (16, 12'd112, 20));     // RES2[28] = 0xFFFF_FFFE

        emit_li(14, 32'h1234_5678);
        emit_li(15, 32'h9ABC_DEF1);
        emit(MUL   (16, 14, 15));          // low
        emit(MULH  (17, 14, 15));          // signed high
        emit(MULHU (18, 14, 15));          // unsigned high
        emit(MUL   (19, 0, 15));           // 0 * x low = 0
        emit(SW    (16, 12'd116, 20));     // RES2[29]
        emit(SW    (17, 12'd120, 20));     // RES2[30]
        emit(SW    (18, 12'd124, 20));     // RES2[31]
        emit(SW    (19, 12'd128, 20));     // RES2[32] = 0

        // Back-to-back RAW forwarding hazards (all single-cycle adjacent)
        // x0 write must never forward
        emit(ADDI  (0, 0, 12'h555));
        emit(ADD   (16, 0, 0));            // 0
        emit(SW    (16, 12'd132, 20));     // RES2[33] = 0

        // LUI -> ADDI, AUIPC -> ADDI -> SUB (rs1 & rs2 forward)
        emit(LUI   (14, 20'h12345));
        emit(ADDI  (16, 14, 12'h678));     // 0x1234_5678
        emit(SW    (16, 12'd136, 20));     // RES2[34] = 0x1234_5678
        emit(AUIPC (14, 20'h00001));
        emit(ADDI  (15, 14, 12'd9));
        emit(SUB   (16, 15, 14));          // 9
        emit(SW    (16, 12'd140, 20));     // RES2[35] = 9

        // Aligned LW -> ADD (both rs1 & rs2), unaligned LW/LH/LHU/LB -> ADDI
        emit_li(21, UNALIGN_ADDR);
        emit(LW    (14, 12'd30, 21));      // 0x1234_5678 (cross-line unaligned)
        emit(ADD   (16, 14, 14));          // 0x2468_ACF0
        emit(SW    (16, 12'd144, 20));     // RES2[36] = 0x2468_ACF0
        emit(LH    (14, 12'd1, 21));       // 0xFFFF_FEDC
        emit(ADDI  (16, 14, 12'd4));       // 0xFFFF_FEE0
        emit(LHU   (14, 12'd1, 21));       // 0x0000_FEDC
        emit(ADDI  (17, 14, 12'd4));       // 0x0000_FEE0
        emit(SW    (16, 12'd148, 20));     // RES2[37] = 0xFFFF_FEE0
        emit(SW    (17, 12'd152, 20));     // RES2[38] = 0x0000_FEE0

        // Aligned LW hit -> ADD, MUL/MULH/DIV/REM/CUSTOM-0 -> ADD (back-to-back)
        emit(SW    (17, 12'd8, 21));       // 0x0000_FEE0
        emit(LW    (14, 12'd8, 21));       // aligned word hit
        emit(ADD   (16, 14, 14));          // 0x0001_FDC0
        emit(ADDI  (14, 0, 12'd11));
        emit(ADDI  (15, 0, 12'd7));
        emit(MUL   (17, 14, 15));          // 77
        emit(ADDI  (17, 17, 12'd3));       // 80 (forward from M_MUL3)
        emit(DIV   (18, 17, 15));          // 80 / 7 = 11 (forward from M_SIGN)
        emit(ADDI  (18, 18, 12'd1));       // 12
        emit(REM   (19, 17, 15));          // 80 % 7 = 3
        emit(ADDI  (19, 19, 12'd10));      // 13
        emit(CUSTOM0(7'd5, 18, 19, 3'd0, 14)); // 12 + 13 + 5 = 30
        emit(ADDI  (14, 14, 12'd2));       // 32 (forward from CFU_WAIT)
        emit(ADD   (16, 16, 14));          // 0x0001_FDE0
        emit(SW    (16, 12'd156, 20));     // RES2[39] = 0x0001_FDE0

        // I-cache miss right after RETIRE writeback:
        // Pad to 0x6000_051C (last word of a fresh uncached line), write x14,
        // cross into uncached 0x6000_0520, verify x14 committed cleanly.
        emit_li(1, 32'h6000_051C);
        emit(JALR  (0, 1, 12'd0));
        // Save return point right after; place stub at 0x6000_051C
        begin : emit_icache_miss_wb
            reg [31:0] ret_pc;
            ret_pc = pc_emit;
            pc_emit = 32'h6000_051C;
            emit(ADDI(14, 0, 12'h3AB));    // at 0x6000_051C (line 0x500) -> RETIRE wb_en=1
            emit(ADD (16, 14, 14));        // at 0x6000_0520 (line 0x520) -> I-cache miss!
            emit(SW  (16, 12'd160, 20));   // RES2[40] = 0x756
            emit_li(1, ret_pc);
            emit(JALR(0, 1, 12'd0));
            pc_emit = ret_pc;
        end

        // Aligned single-line CPI benchmarks (zero I-cache misses inside probe)
        // Line 0x6000_0600: CSRRS; ADDI x 4; CSRRS; SW; ret
        emit_li(1, 32'h6000_0600);
        emit(JALR(1, 1, 12'd0));
        emit_li(1, 32'h6000_0620);
        emit(JALR(1, 1, 12'd0));
        emit(SW  (26, 12'd164, 20));       // RES2[41] = 4x ADDI mcycle delta
        emit(SW  (27, 12'd168, 20));       // RES2[42] = 4x MUL mcycle delta
        begin : emit_cpi_probes
            reg [31:0] saved_pc;
            saved_pc = pc_emit;
            pc_emit = 32'h6000_0600;
            emit(CSRRS(14, 12'hb00, 0));
            emit(ADDI (16, 0, 12'd1));
            emit(ADDI (16, 16, 12'd2));
            emit(ADDI (16, 16, 12'd3));
            emit(ADDI (16, 16, 12'd4));
            emit(CSRRS(15, 12'hb00, 0));
            emit(SUB  (26, 15, 14));
            emit(JALR (0, 1, 12'd0));

            pc_emit = 32'h6000_0620;
            emit(CSRRS(14, 12'hb00, 0));
            emit(MUL  (16, 15, 14));
            emit(MUL  (16, 16, 15));
            emit(MUL  (16, 16, 14));
            emit(MUL  (16, 16, 15));
            emit(CSRRS(15, 12'hb00, 0));
            emit(SUB  (27, 15, 14));
            emit(JALR (0, 1, 12'd0));
            pc_emit = saved_pc;
        end

        // Clean RES2 lines (0..176 bytes = 6 x 32-byte cache lines)
        emit(CBO_CLEAN(20));
        emit(ADDI  (27, 20, 12'd32));
        emit(CBO_CLEAN(27));
        emit(ADDI  (27, 20, 12'd64));
        emit(CBO_CLEAN(27));
        emit(ADDI  (27, 20, 12'd96));
        emit(CBO_CLEAN(27));
        emit(ADDI  (27, 20, 12'd128));
        emit(CBO_CLEAN(27));
        emit(ADDI  (27, 20, 12'd160));
        emit(CBO_CLEAN(27));

        // Restore x20 = RES_BASE for final sentinel
        emit_li(20, RES_BASE);

        // 19. Dirty writes for Mid-Run CPU Reset D-Cache Coherency Test (Phase A)
        emit_li(28, COH_ADDR);
        emit_li(14, 32'hDEAD_BEEF);
        emit(SW    (14, 12'd0, 28));
        emit_li(14, 32'h1122_3344);
        emit(SW    (14, 12'd4, 28));

        // 20. Done sentinel: RES[15] = 0xCAFE_BABE, flush RES[0..15], spin
        emit_li(14, 32'hCAFE_BABE);
        emit(SW    (14, 12'd60, 20));
        emit(CBO_CLEAN(20));
        emit(ADDI  (27, 20, 12'd32));
        emit(CBO_CLEAN(27));
        emit(JAL   (0, 21'd0));

        // Reset sequence
        rst_n = 1'b0;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;

        // Wait up to 25,000 cycles for sentinel RES[15] == 0xCAFE_BABE
        begin : wait_done
            integer cyc;
            for (cyc = 0; cyc < 25000; cyc = cyc + 1) begin
                @(posedge clk);
                if (cyc % 2000 == 0)
                    $display("  [cyc %0d] pc=0x%08x ibus_req=%b ibus_addr=0x%08x dbus_rm=%b dbus_wm=%b dbus_addr=0x%08x uart_tx=%0d",
                             cyc, dut.pc, ibus_req_rm, ibus_rm_addr,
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

        // Verify core results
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
        check_eq("RES[13] CUSTOM-0 ver",    get_word(RES_BASE + 52), 32'h4E08_0880);
        check_eq("RES[14] SMC+fence.i",     get_word(RES_BASE + 56), 32'h0000_0321);
        check_eq("DDR[0x60004000] cleaned", get_word(32'h6000_4000), 32'h0000_05A5);

        // Verify extended results
        check_eq("RES2[0]  MULH(-2,3)",          get_word(RES2_BASE +  0), 32'hFFFF_FFFF);
        check_eq("RES2[1]  MULHSU(MIN,-1)",      get_word(RES2_BASE +  4), 32'h8000_0000);
        check_eq("RES2[2]  MULHU(-1,-1)",        get_word(RES2_BASE +  8), 32'hFFFF_FFFE);
        check_eq("RES2[3]  DIV(MIN,-1)",         get_word(RES2_BASE + 12), 32'h8000_0000);
        check_eq("RES2[4]  REM(MIN,-1)",         get_word(RES2_BASE + 16), 32'h0000_0000);
        check_eq("RES2[5]  DIV(MIN,0)",          get_word(RES2_BASE + 20), 32'hFFFF_FFFF);
        check_eq("RES2[6]  REM(MIN,0)",          get_word(RES2_BASE + 24), 32'h8000_0000);
        check_eq("RES2[7]  DIVU(MIN,0)",         get_word(RES2_BASE + 28), 32'hFFFF_FFFF);
        check_eq("RES2[8]  REMU(MIN,0)",         get_word(RES2_BASE + 32), 32'h8000_0000);
        check_eq("RES2[9]  MULH(0,-1)",          get_word(RES2_BASE + 36), 32'h0000_0000);
        check_eq("RES2[10] MULH(MIN,2)",         get_word(RES2_BASE + 40), 32'hFFFF_FFFF);
        check_eq("RES2[11] SLLI 19",             get_word(RES2_BASE + 44), 32'h0018_0000);
        check_eq("RES2[12] SRLI 21",             get_word(RES2_BASE + 48), 32'h0000_0400);
        check_eq("RES2[13] SRAI 23",             get_word(RES2_BASE + 52), 32'hFFFF_FF00);
        check_eq("RES2[14] Unaligned X-line LW", get_word(RES2_BASE + 56), 32'h1234_5678);
        check_eq("RES2[15] Unaligned X-line LH", get_word(RES2_BASE + 60), 32'h0000_3456);
        check_eq("RES2[16] Unaligned LH s-ext",  get_word(RES2_BASE + 64), 32'hFFFF_FEDC);
        check_eq("RES2[17] Unaligned LHU z-ext", get_word(RES2_BASE + 68), 32'h0000_FEDC);
        check_eq("RES2[18] mcycleh",             get_word(RES2_BASE + 72), 32'h0000_0000);
        check_eq("RES2[19] 256MiB I-cache",      get_word(RES2_BASE + 76), 32'h0000_068A);
        begin : check_dsp_raw
            reg [63:0] exp_ss, exp_uu;
            exp_ss = $signed({{32{1'b0}}, 32'h1234_5678}) * $signed({{32{1'b1}}, 32'h9ABC_DEF1});
            exp_uu = 64'h0000_0000_1234_5678 * 64'h0000_0000_9ABC_DEF1;
            check_eq("RES2[20] MUL(-1,-1)",      get_word(RES2_BASE +  80), 32'h0000_0001);
            check_eq("RES2[21] MULH(-1,-1)",     get_word(RES2_BASE +  84), 32'h0000_0000);
            check_eq("RES2[22] MULHSU(-1,-1)",   get_word(RES2_BASE +  88), 32'hFFFF_FFFF);
            check_eq("RES2[23] MUL(MIN,MIN)",    get_word(RES2_BASE +  92), 32'h0000_0000);
            check_eq("RES2[24] MULH(MIN,MIN)",   get_word(RES2_BASE +  96), 32'h4000_0000);
            check_eq("RES2[25] MULHU(MIN,MIN)",  get_word(RES2_BASE + 100), 32'h4000_0000);
            check_eq("RES2[26] MULH(MIN,MAX)",   get_word(RES2_BASE + 104), 32'hC000_0000);
            check_eq("RES2[27] MULHSU(MIN,MAX)", get_word(RES2_BASE + 108), 32'hC000_0000);
            check_eq("RES2[28] MULHSU(-2,8001)", get_word(RES2_BASE + 112), 32'hFFFF_FFFE);
            check_eq("RES2[29] MUL(1234,9ABC)",  get_word(RES2_BASE + 116), exp_uu[31:0]);
            check_eq("RES2[30] MULH(1234,9ABC)", get_word(RES2_BASE + 120), exp_ss[63:32]);
            check_eq("RES2[31] MULHU(1234,9ABC)",get_word(RES2_BASE + 124), exp_uu[63:32]);
            check_eq("RES2[32] MUL(0,x)",        get_word(RES2_BASE + 128), 32'h0000_0000);
            check_eq("RES2[33] x0 no-forward",   get_word(RES2_BASE + 132), 32'h0000_0000);
            check_eq("RES2[34] RAW LUI->ADDI",   get_word(RES2_BASE + 136), 32'h1234_5678);
            check_eq("RES2[35] RAW AUIPC->SUB",  get_word(RES2_BASE + 140), 32'h0000_0009);
            check_eq("RES2[36] RAW XLW->ADD",    get_word(RES2_BASE + 144), 32'h2468_ACF0);
            check_eq("RES2[37] RAW LH->ADDI",    get_word(RES2_BASE + 148), 32'hFFFF_FEE0);
            check_eq("RES2[38] RAW LHU->ADDI",   get_word(RES2_BASE + 152), 32'h0000_FEE0);
            check_eq("RES2[39] RAW LW+M+D+NPU",  get_word(RES2_BASE + 156), 32'h0001_FDE0);
            check_eq("RES2[40] WB->Imiss->ADD",  get_word(RES2_BASE + 160), 32'h0000_0756);
            $display(">> [TB] Aligned single-line CPI probe: 4x ADDI+CSR delta = %0d cyc | 4x MUL+CSR delta = %0d cyc",
                     get_word(RES2_BASE + 164), get_word(RES2_BASE + 168));
            check_eq("RES2[41] 4xADDI delta=15", get_word(RES2_BASE + 164), 32'd15);
            check_eq("RES2[42] 4xMUL  delta=27", get_word(RES2_BASE + 168), 32'd27);
        end
        check_eq("DDR[FLUSH_ADDR] cbo.flush",    get_word(FLUSH_ADDR),     32'hF1A5_0011);
        check_eq("DDR[FENCE_ADDR] fence rw,rw",  get_word(FENCE_ADDR),     32'hFE4C_E001);
        for (i = 0; i < 8; i = i + 1) begin
            check_eq("DDR[ZERO_ADDR] cbo.zero",  get_word(ZERO_ADDR + i*4), 32'h0000_0000);
        end

        if (!npu_seen) begin
            $display("FAIL: NPU start was never asserted");
            errors = errors + 1;
        end
        $display(">> [TB] D-cache writebacks observed (Phase A): %0d", wb_count);

        // =====================================================================
        // Mid-Run CPU Reset D-Cache Coherency Test
        // =====================================================================
        $display(">> [TB] Starting Mid-Run CPU Reset D-Cache Coherency Test...");

        if (get_word(COH_ADDR + 0) === 32'hDEAD_BEEF || get_word(COH_ADDR + 4) === 32'h1122_3344) begin
            $display("FAIL: Phase A COH_ADDR was unexpectedly evicted to DDR before reset (got %08x, %08x)",
                     get_word(COH_ADDR + 0), get_word(COH_ADDR + 4));
            errors = errors + 1;
        end else begin
            $display("PASS: Phase A DDR[COH_ADDR] does not yet have dirty data (0x%08x, 0x%08x)",
                     get_word(COH_ADDR + 0), get_word(COH_ADDR + 4));
        end

        coh_set = data_set(COH_ADDR[13:5], COH_ADDR[22:14]);
        if (!(dut.dtags[coh_set][19] && dut.dtags[coh_set][18] &&
              dut.dtags[coh_set][17:0] == COH_ADDR[31:14])) begin
            $display("FAIL: Phase A COH_ADDR line (set=0x%03x) is not valid+dirty in dtags (got=0x%05x)!",
                     coh_set, dut.dtags[coh_set]);
            errors = errors + 1;
        end else begin
            $display("PASS: Phase A COH_ADDR line (set=0x%03x) is valid+dirty in dtags", coh_set);
        end

        // Phase B: Assert rst_n = 0, overwrite DDR[COH_ADDR], load Phase C program
        rst_n = 1'b0;
        repeat (10) @(posedge clk);

        if (dut.state !== 6'd0) begin
            $display("FAIL: CPU did not enter INIT state on !rst_n! (state=%0d)", dut.state);
            errors = errors + 1;
        end else begin
            $display("PASS: Phase B CPU entered INIT state on !rst_n");
        end

        put_word(COH_ADDR + 0, 32'hCAFE_BABE);
        put_word(COH_ADDR + 4, 32'h5566_7788);
        put_word(COH_RES_BASE + 0, 32'd0);
        put_word(COH_RES_BASE + 4, 32'd0);
        put_word(COH_RES_BASE + 8, 32'd0);

        pc_emit = 32'h6000_0000;
        emit(FENCE_I(0));
        emit_li(28, COH_ADDR);
        emit_li(20, COH_RES_BASE);
        emit(LW  (14, 12'd0, 28));
        emit(LW  (15, 12'd4, 28));
        emit(SW  (14, 12'd0, 20));
        emit(SW  (15, 12'd4, 20));
        emit_li(16, 32'h600D_F00D);
        emit(SW  (16, 12'd8, 20));
        emit(CBO_CLEAN(20));
        emit(JAL (0, 21'd0));

        in_phase_c = 1'b1;
        coh_wb_during_phase_c = 0;
        @(posedge clk);
        rst_n = 1'b1;

        begin : wait_phase_c
            integer cyc;
            for (cyc = 0; cyc < 15000; cyc = cyc + 1) begin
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
        check_eq("Phase C DDR[COH_ADDR+0]", get_word(COH_ADDR + 0),     32'hCAFE_BABE);
        check_eq("Phase C DDR[COH_ADDR+4]", get_word(COH_ADDR + 4),     32'h5566_7788);
        check_eq("Phase C CPU read[0]",     get_word(COH_RES_BASE + 0), 32'hCAFE_BABE);
        check_eq("Phase C CPU read[1]",     get_word(COH_RES_BASE + 4), 32'h5566_7788);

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
