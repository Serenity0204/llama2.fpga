`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Phase 4.2 Full AXI4-Checking RTL Testbench for llama2.fpga NPU.
//
// Features:
//   - 4 MiB 128-bit DDR model initialized to sentinel 0xA5 (loads ddr_init.hex)
//   - Up to 8 outstanding read bursts & 8 outstanding write responses
//   - Configurable random AXI4 stalls (+stall=0..90, +seed=<int>)
//   - Strict AXI4 protocol assertions:
//       * 4 KiB boundary crossing on every AR and AW burst
//       * ARSIZE/AWSIZE == 3'b100, BURST == 2'b01, LEN < 64, 16B alignment
//       * AWVALID/ARVALID/WVALID & payload stability while !READY
//       * WLAST exact beat == AWLEN
//       * X/Z checks on control/status/address/data
//   - Dedicated RRESP=SLVERR / BRESP=SLVERR error injection + recovery checks
//   - Performance counter reporting (busy, rd_beats, rd_stalls, wr_beats)
//////////////////////////////////////////////////////////////////////////////////

module npu_tb;
    localparam integer DDR_BYTES = 4 * 1024 * 1024;
    localparam integer DDR_WORDS = DDR_BYTES / 16;
    localparam integer EXP_MAX   = 1024 * 1024;
    localparam integer Q_DEPTH   = 16;

    // ------------------------------------------------------------------------
    // Clock & Reset (81.25 MHz -> ~12.308 ns period)
    // ------------------------------------------------------------------------
    reg clk   = 1'b0;
    reg rst_n = 1'b0;
    always #6 clk = ~clk;

    // ------------------------------------------------------------------------
    // DUT signals
    // ------------------------------------------------------------------------
    reg  [31:0]  rs1_i     = 32'd0;
    reg  [31:0]  rs2_i     = 32'd0;
    wire [31:0]  NPU_out;
    reg          NPU_start = 1'b0;
    wire         NPU_done;
    reg  [3:0]   funct3_i  = 4'd0;
    reg  [31:0]  funct7_i  = 32'd0;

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
    reg          M_AXI_AWREADY = 1'b1;

    wire [127:0] M_AXI_WDATA;
    wire [15:0]  M_AXI_WSTRB;
    wire         M_AXI_WLAST;
    wire         M_AXI_WVALID;
    reg          M_AXI_WREADY = 1'b1;

    reg  [1:0]   M_AXI_BRESP  = 2'b00;
    reg          M_AXI_BVALID = 1'b0;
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
    reg          M_AXI_ARREADY = 1'b1;

    reg  [3:0]   M_AXI_RID    = 4'd0;
    reg  [127:0] M_AXI_RDATA  = 128'd0;
    reg  [1:0]   M_AXI_RRESP  = 2'b00;
    reg          M_AXI_RLAST  = 1'b0;
    reg          M_AXI_RVALID = 1'b0;
    wire         M_AXI_RREADY;

    NPU dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .rs1_i         (rs1_i),
        .rs2_i         (rs2_i),
        .NPU_out       (NPU_out),
        .NPU_start     (NPU_start),
        .NPU_done      (NPU_done),
        .funct3_i      (funct3_i),
        .funct7_i      (funct7_i),
        .M_AXI_AWADDR  (M_AXI_AWADDR),
        .M_AXI_AWLEN   (M_AXI_AWLEN),
        .M_AXI_AWSIZE  (M_AXI_AWSIZE),
        .M_AXI_AWBURST (M_AXI_AWBURST),
        .M_AXI_AWLOCK  (M_AXI_AWLOCK),
        .M_AXI_AWCACHE (M_AXI_AWCACHE),
        .M_AXI_AWPROT  (M_AXI_AWPROT),
        .M_AXI_AWQOS   (M_AXI_AWQOS),
        .M_AXI_AWUSER  (M_AXI_AWUSER),
        .M_AXI_AWVALID (M_AXI_AWVALID),
        .M_AXI_AWREADY (M_AXI_AWREADY),
        .M_AXI_WDATA   (M_AXI_WDATA),
        .M_AXI_WSTRB   (M_AXI_WSTRB),
        .M_AXI_WLAST   (M_AXI_WLAST),
        .M_AXI_WVALID  (M_AXI_WVALID),
        .M_AXI_WREADY  (M_AXI_WREADY),
        .M_AXI_BRESP   (M_AXI_BRESP),
        .M_AXI_BVALID  (M_AXI_BVALID),
        .M_AXI_BREADY  (M_AXI_BREADY),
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

    // ------------------------------------------------------------------------
    // Memories
    // ------------------------------------------------------------------------
    reg [127:0] ddr [0:DDR_WORDS-1];
    reg [7:0]   exp_mem [0:EXP_MAX-1];

    // ------------------------------------------------------------------------
    // Plusargs & statistics
    // ------------------------------------------------------------------------
    integer stall_pct   = 0;
    integer rng_seed    = 12345;
    integer rng_state   = 12345;
    integer errors      = 0;
    integer proto_errs  = 0;
    integer cmd_count   = 0;
    integer check_count = 0;
    integer ar_count    = 0;
    integer aw_count    = 0;
    integer w_count     = 0;
    integer r_count     = 0;
    integer rerr_inj_n  = 0;
    integer berr_inj_n  = 0;
    reg [8*256-1:0] vecdir;
    reg [8*128-1:0] cur_label = "init";

    // Error injection flags
    reg        inj_rerr_armed = 1'b0;
    reg [31:0] inj_rerr_addr  = 32'd0;
    reg        inj_berr_armed = 1'b0;
    reg [31:0] inj_berr_addr  = 32'd0;

    // Simple deterministic PRNG returning 0..99
    function integer rand_pct;
        input integer dummy;
        reg [31:0] x;
        begin
            x = rng_state;
            x = x ^ (x << 13);
            x = x ^ (x >> 17);
            x = x ^ (x << 5);
            if (x == 32'd0) x = 32'hACE1_1234;
            rng_state = x;
            rand_pct = x % 100;
        end
    endfunction

    // ------------------------------------------------------------------------
    // AXI4 Protocol Assertions
    // ------------------------------------------------------------------------
    reg         prev_ar_stall = 1'b0;
    reg [31:0]  prev_ar_addr  = 32'd0;
    reg [7:0]   prev_ar_len   = 8'd0;
    reg [2:0]   prev_ar_size  = 3'd0;
    reg [1:0]   prev_ar_burst = 2'd0;
    reg [3:0]   prev_ar_cache = 4'd0;
    reg [2:0]   prev_ar_prot  = 3'd0;
    reg         prev_ar_lock  = 1'b0;
    reg [3:0]   prev_ar_qos   = 4'd0;
    reg [15:0]  prev_ar_user  = 16'd0;

    reg         prev_aw_stall = 1'b0;
    reg [31:0]  prev_aw_addr  = 32'd0;
    reg [7:0]   prev_aw_len   = 8'd0;
    reg [2:0]   prev_aw_size  = 3'd0;
    reg [1:0]   prev_aw_burst = 2'd0;
    reg [3:0]   prev_aw_cache = 4'd0;
    reg [2:0]   prev_aw_prot  = 3'd0;
    reg         prev_aw_lock  = 1'b0;
    reg [3:0]   prev_aw_qos   = 4'd0;
    reg [15:0]  prev_aw_user  = 16'd0;

    reg         prev_w_stall  = 1'b0;
    reg [127:0] prev_w_data   = 128'd0;
    reg [15:0]  prev_w_strb   = 16'd0;
    reg         prev_w_last   = 1'b0;

    always @(posedge clk) begin
        if (!rst_n) begin
            prev_ar_stall <= 1'b0;
            prev_aw_stall <= 1'b0;
            prev_w_stall  <= 1'b0;
        end else begin
            // Check AR stability while stalled
            if (prev_ar_stall) begin
                if (!M_AXI_ARVALID || M_AXI_ARADDR !== prev_ar_addr || M_AXI_ARLEN !== prev_ar_len ||
                    M_AXI_ARSIZE !== prev_ar_size || M_AXI_ARBURST !== prev_ar_burst ||
                    M_AXI_ARCACHE !== prev_ar_cache || M_AXI_ARPROT !== prev_ar_prot ||
                    M_AXI_ARLOCK !== prev_ar_lock || M_AXI_ARQOS !== prev_ar_qos ||
                    M_AXI_ARUSER !== prev_ar_user) begin
                    $display("AXI ERR [%0s]: AR channel changed while !ARREADY", cur_label);
                    proto_errs = proto_errs + 1;
                end
            end
            prev_ar_stall <= M_AXI_ARVALID && !M_AXI_ARREADY;
            prev_ar_addr  <= M_AXI_ARADDR;
            prev_ar_len   <= M_AXI_ARLEN;
            prev_ar_size  <= M_AXI_ARSIZE;
            prev_ar_burst <= M_AXI_ARBURST;
            prev_ar_cache <= M_AXI_ARCACHE;
            prev_ar_prot  <= M_AXI_ARPROT;
            prev_ar_lock  <= M_AXI_ARLOCK;
            prev_ar_qos   <= M_AXI_ARQOS;
            prev_ar_user  <= M_AXI_ARUSER;

            // Check AW stability while stalled
            if (prev_aw_stall) begin
                if (!M_AXI_AWVALID || M_AXI_AWADDR !== prev_aw_addr || M_AXI_AWLEN !== prev_aw_len ||
                    M_AXI_AWSIZE !== prev_aw_size || M_AXI_AWBURST !== prev_aw_burst ||
                    M_AXI_AWCACHE !== prev_aw_cache || M_AXI_AWPROT !== prev_aw_prot ||
                    M_AXI_AWLOCK !== prev_aw_lock || M_AXI_AWQOS !== prev_aw_qos ||
                    M_AXI_AWUSER !== prev_aw_user) begin
                    $display("AXI ERR [%0s]: AW channel changed while !AWREADY", cur_label);
                    proto_errs = proto_errs + 1;
                end
            end
            prev_aw_stall <= M_AXI_AWVALID && !M_AXI_AWREADY;
            prev_aw_addr  <= M_AXI_AWADDR;
            prev_aw_len   <= M_AXI_AWLEN;
            prev_aw_size  <= M_AXI_AWSIZE;
            prev_aw_burst <= M_AXI_AWBURST;
            prev_aw_cache <= M_AXI_AWCACHE;
            prev_aw_prot  <= M_AXI_AWPROT;
            prev_aw_lock  <= M_AXI_AWLOCK;
            prev_aw_qos   <= M_AXI_AWQOS;
            prev_aw_user  <= M_AXI_AWUSER;

            // Check W stability while stalled
            if (prev_w_stall) begin
                if (!M_AXI_WVALID || M_AXI_WDATA !== prev_w_data ||
                    M_AXI_WSTRB !== prev_w_strb || M_AXI_WLAST !== prev_w_last) begin
                    $display("AXI ERR [%0s]: W channel changed while !WREADY", cur_label);
                    proto_errs = proto_errs + 1;
                end
            end
            prev_w_stall <= M_AXI_WVALID && !M_AXI_WREADY;
            prev_w_data  <= M_AXI_WDATA;
            prev_w_strb  <= M_AXI_WSTRB;
            prev_w_last  <= M_AXI_WLAST;

            // Check X/Z on valids & done
            if (^M_AXI_ARVALID === 1'bx || ^M_AXI_AWVALID === 1'bx ||
                ^M_AXI_WVALID  === 1'bx || ^NPU_done      === 1'bx) begin
                $display("AXI ERR [%0s]: X/Z on valid/done signal", cur_label);
                proto_errs = proto_errs + 1;
            end
            if (NPU_done && (^NPU_out === 1'bx)) begin
                $display("AXI ERR [%0s]: X/Z on NPU_out when NPU_done=1", cur_label);
                proto_errs = proto_errs + 1;
            end

            // Check AR burst properties on handshake
            if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                if (M_AXI_ARSIZE !== 3'b100 || M_AXI_ARBURST !== 2'b01) begin
                    $display("AXI ERR [%0s]: ARSIZE=%b ARBURST=%b", cur_label, M_AXI_ARSIZE, M_AXI_ARBURST);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_ARLEN >= 8'd64) begin
                    $display("AXI ERR [%0s]: ARLEN=%0d >= 64", cur_label, M_AXI_ARLEN);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_ARADDR[3:0] !== 4'd0) begin
                    $display("AXI ERR [%0s]: ARADDR=%08x unaligned", cur_label, M_AXI_ARADDR);
                    proto_errs = proto_errs + 1;
                end
                if (({1'b0, M_AXI_ARADDR[11:0]} + (({5'd0, M_AXI_ARLEN} + 13'd1) << 4)) > 13'd4096) begin
                    $display("AXI ERR [%0s]: AR burst crosses 4 KiB boundary! addr=%08x len=%0d",
                             cur_label, M_AXI_ARADDR, M_AXI_ARLEN);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_ARADDR >= DDR_BYTES || (M_AXI_ARADDR + (({24'd0, M_AXI_ARLEN} + 32'd1) << 4)) > DDR_BYTES) begin
                    $display("AXI ERR [%0s]: AR out of DDR bounds addr=%08x len=%0d",
                             cur_label, M_AXI_ARADDR, M_AXI_ARLEN);
                    proto_errs = proto_errs + 1;
                end
            end

            // Check AW burst properties on handshake
            if (M_AXI_AWVALID && M_AXI_AWREADY) begin
                if (M_AXI_AWSIZE !== 3'b100 || M_AXI_AWBURST !== 2'b01) begin
                    $display("AXI ERR [%0s]: AWSIZE=%b AWBURST=%b", cur_label, M_AXI_AWSIZE, M_AXI_AWBURST);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_AWLEN >= 8'd64) begin
                    $display("AXI ERR [%0s]: AWLEN=%0d >= 64", cur_label, M_AXI_AWLEN);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_AWADDR[3:0] !== 4'd0) begin
                    $display("AXI ERR [%0s]: AWADDR=%08x unaligned", cur_label, M_AXI_AWADDR);
                    proto_errs = proto_errs + 1;
                end
                if (({1'b0, M_AXI_AWADDR[11:0]} + (({5'd0, M_AXI_AWLEN} + 13'd1) << 4)) > 13'd4096) begin
                    $display("AXI ERR [%0s]: AW burst crosses 4 KiB boundary! addr=%08x len=%0d",
                             cur_label, M_AXI_AWADDR, M_AXI_AWLEN);
                    proto_errs = proto_errs + 1;
                end
                if (M_AXI_AWADDR >= DDR_BYTES || (M_AXI_AWADDR + (({24'd0, M_AXI_AWLEN} + 32'd1) << 4)) > DDR_BYTES) begin
                    $display("AXI ERR [%0s]: AW out of DDR bounds addr=%08x len=%0d",
                             cur_label, M_AXI_AWADDR, M_AXI_AWLEN);
                    proto_errs = proto_errs + 1;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // AXI4 Read Slave (up to 8 outstanding AR bursts)
    // ------------------------------------------------------------------------
    reg [31:0] ar_q_addr [0:Q_DEPTH-1];
    reg [7:0]  ar_q_len  [0:Q_DEPTH-1];
    reg        ar_q_rerr [0:Q_DEPTH-1];
    reg [3:0]  ar_q_head = 4'd0;
    reg [3:0]  ar_q_tail = 4'd0;
    reg [4:0]  ar_q_cnt  = 5'd0;

    reg        r_active  = 1'b0;
    reg [31:0] r_addr    = 32'd0;
    reg [7:0]  r_rem     = 8'd0;
    reg        r_err_b   = 1'b0;

    wire ar_fire = M_AXI_ARVALID && M_AXI_ARREADY;
    wire r_fire  = M_AXI_RVALID  && M_AXI_RREADY;

    // Temporary variables for NBA-safe read/write slave logic
    reg        ar_hit;
    reg [31:0] ar_end_addr;
    reg        do_ar_push;
    reg        do_ar_pop;
    reg [31:0] next_r_addr;
    reg [7:0]  next_r_rem;
    reg        next_r_err;
    reg        start_next_r;
    reg        r_stall_now;

    always @(posedge clk) begin
        if (!rst_n) begin
            ar_q_head     <= 4'd0;
            ar_q_tail     <= 4'd0;
            ar_q_cnt      <= 5'd0;
            r_active      <= 1'b0;
            r_addr        <= 32'd0;
            r_rem         <= 8'd0;
            r_err_b       <= 1'b0;
            M_AXI_ARREADY <= 1'b1;
            M_AXI_RVALID  <= 1'b0;
            M_AXI_RDATA   <= 128'd0;
            M_AXI_RRESP   <= 2'b00;
            M_AXI_RLAST   <= 1'b0;
            M_AXI_RID     <= 4'd0;
        end else begin
            // Randomize ARREADY (leave room in queue)
            if (ar_q_cnt >= 5'd8) begin
                M_AXI_ARREADY <= 1'b0;
            end else if (stall_pct == 0) begin
                M_AXI_ARREADY <= 1'b1;
            end else begin
                M_AXI_ARREADY <= (rand_pct(0) >= stall_pct);
            end

            do_ar_push = 1'b0;
            do_ar_pop  = 1'b0;
            start_next_r = 1'b0;

            if (ar_fire) begin
                ar_count = ar_count + 1;
                ar_end_addr = M_AXI_ARADDR + (({24'd0, M_AXI_ARLEN} + 32'd1) << 4);
                ar_hit = inj_rerr_armed && (inj_rerr_addr >= M_AXI_ARADDR) && (inj_rerr_addr < ar_end_addr);
                if (ar_hit) begin
                    inj_rerr_armed = 1'b0;
                    rerr_inj_n = rerr_inj_n + 1;
                end
                ar_q_addr[ar_q_tail] <= M_AXI_ARADDR;
                ar_q_len[ar_q_tail]  <= M_AXI_ARLEN;
                ar_q_rerr[ar_q_tail] <= ar_hit;
                ar_q_tail            <= ar_q_tail + 4'd1;
                do_ar_push           = 1'b1;
            end

            // Decide if we stall launching a new R beat (only when RVALID is low or completing handshake)
            r_stall_now = (stall_pct > 0) && (rand_pct(0) < stall_pct);

            if (!M_AXI_RVALID || r_fire) begin
                if (M_AXI_RVALID && r_fire) begin
                    r_count = r_count + 1;
                    if (!M_AXI_RLAST) begin
                        // Continue current burst
                        next_r_addr  = r_addr + 32'd16;
                        next_r_rem   = r_rem - 8'd1;
                        next_r_err   = r_err_b;
                        start_next_r = 1'b1;
                        if (r_stall_now) begin
                            r_addr       <= next_r_addr;
                            r_rem        <= next_r_rem;
                            r_err_b      <= next_r_err;
                            r_active     <= 1'b1;
                            M_AXI_RVALID <= 1'b0;
                            M_AXI_RLAST  <= 1'b0;
                            M_AXI_RRESP  <= 2'b00;
                        end else begin
                            r_addr       <= next_r_addr;
                            r_rem        <= next_r_rem;
                            r_err_b      <= next_r_err;
                            r_active     <= 1'b1;
                            M_AXI_RVALID <= 1'b1;
                            M_AXI_RDATA  <= ddr[next_r_addr[21:4]];
                            M_AXI_RLAST  <= (next_r_rem == 8'd0);
                            M_AXI_RRESP  <= (next_r_err && (next_r_rem == 8'd0)) ? 2'b10 : 2'b00;
                        end
                    end else begin
                        // Finished current burst
                        r_active <= 1'b0;
                        if (ar_q_cnt != 5'd0 && !r_stall_now) begin
                            next_r_addr  = ar_q_addr[ar_q_head];
                            next_r_rem   = ar_q_len[ar_q_head];
                            next_r_err   = ar_q_rerr[ar_q_head];
                            ar_q_head    <= ar_q_head + 4'd1;
                            do_ar_pop    = 1'b1;
                            r_addr       <= next_r_addr;
                            r_rem        <= next_r_rem;
                            r_err_b      <= next_r_err;
                            r_active     <= 1'b1;
                            M_AXI_RVALID <= 1'b1;
                            M_AXI_RDATA  <= ddr[next_r_addr[21:4]];
                            M_AXI_RLAST  <= (next_r_rem == 8'd0);
                            M_AXI_RRESP  <= (next_r_err && (next_r_rem == 8'd0)) ? 2'b10 : 2'b00;
                        end else begin
                            M_AXI_RVALID <= 1'b0;
                            M_AXI_RLAST  <= 1'b0;
                            M_AXI_RRESP  <= 2'b00;
                        end
                    end
                end else begin
                    // M_AXI_RVALID was 0
                    if (r_active) begin
                        if (!r_stall_now) begin
                            M_AXI_RVALID <= 1'b1;
                            M_AXI_RDATA  <= ddr[r_addr[21:4]];
                            M_AXI_RLAST  <= (r_rem == 8'd0);
                            M_AXI_RRESP  <= (r_err_b && (r_rem == 8'd0)) ? 2'b10 : 2'b00;
                        end
                    end else if (ar_q_cnt != 5'd0 && !r_stall_now) begin
                        next_r_addr  = ar_q_addr[ar_q_head];
                        next_r_rem   = ar_q_len[ar_q_head];
                        next_r_err   = ar_q_rerr[ar_q_head];
                        ar_q_head    <= ar_q_head + 4'd1;
                        do_ar_pop    = 1'b1;
                        r_addr       <= next_r_addr;
                        r_rem        <= next_r_rem;
                        r_err_b      <= next_r_err;
                        r_active     <= 1'b1;
                        M_AXI_RVALID <= 1'b1;
                        M_AXI_RDATA  <= ddr[next_r_addr[21:4]];
                        M_AXI_RLAST  <= (next_r_rem == 8'd0);
                        M_AXI_RRESP  <= (next_r_err && (next_r_rem == 8'd0)) ? 2'b10 : 2'b00;
                    end
                end
            end

            case ({do_ar_push, do_ar_pop})
                2'b10:   ar_q_cnt <= ar_q_cnt + 5'd1;
                2'b01:   ar_q_cnt <= ar_q_cnt - 5'd1;
                default: ar_q_cnt <= ar_q_cnt;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // AXI4 Write Slave (up to 8 outstanding AW bursts & B responses)
    // ------------------------------------------------------------------------
    reg [31:0] aw_q_addr [0:Q_DEPTH-1];
    reg [7:0]  aw_q_len  [0:Q_DEPTH-1];
    reg        aw_q_berr [0:Q_DEPTH-1];
    reg [3:0]  aw_q_head = 4'd0;
    reg [3:0]  aw_q_tail = 4'd0;
    reg [4:0]  aw_q_cnt  = 5'd0;

    reg [1:0]  b_q_resp  [0:Q_DEPTH-1];
    reg [3:0]  b_q_head  = 4'd0;
    reg [3:0]  b_q_tail  = 4'd0;
    reg [4:0]  b_q_cnt   = 5'd0;

    reg [7:0]  w_beat_idx = 8'd0;

    wire aw_fire = M_AXI_AWVALID && M_AXI_AWREADY;
    wire w_fire  = M_AXI_WVALID  && M_AXI_WREADY;
    wire b_fire  = M_AXI_BVALID  && M_AXI_BREADY;

    reg        aw_hit;
    reg [31:0] aw_end_addr;
    reg        do_aw_push;
    reg        do_aw_pop;
    reg        do_b_push;
    reg        do_b_pop;
    reg [31:0] wr_cur_addr;
    reg [7:0]  wr_cur_len;
    reg        wr_cur_berr;
    reg [127:0] merged_w;
    integer    bi;

    always @(posedge clk) begin
        if (!rst_n) begin
            aw_q_head     <= 4'd0;
            aw_q_tail     <= 4'd0;
            aw_q_cnt      <= 5'd0;
            b_q_head      <= 4'd0;
            b_q_tail      <= 4'd0;
            b_q_cnt       <= 5'd0;
            w_beat_idx    <= 8'd0;
            M_AXI_AWREADY <= 1'b1;
            M_AXI_WREADY  <= 1'b1;
            M_AXI_BVALID  <= 1'b0;
            M_AXI_BRESP   <= 2'b00;
        end else begin
            // Randomize AWREADY and WREADY
            if (aw_q_cnt >= 5'd8 || b_q_cnt >= 5'd8) begin
                M_AXI_AWREADY <= 1'b0;
            end else if (stall_pct == 0) begin
                M_AXI_AWREADY <= 1'b1;
            end else begin
                M_AXI_AWREADY <= (rand_pct(0) >= stall_pct);
            end

            if (aw_q_cnt == 5'd0) begin
                M_AXI_WREADY <= 1'b0;
            end else if (stall_pct == 0) begin
                M_AXI_WREADY <= 1'b1;
            end else begin
                M_AXI_WREADY <= (rand_pct(0) >= stall_pct);
            end

            do_aw_push = 1'b0;
            do_aw_pop  = 1'b0;
            do_b_push  = 1'b0;
            do_b_pop   = 1'b0;

            if (aw_fire) begin
                aw_count = aw_count + 1;
                aw_end_addr = M_AXI_AWADDR + (({24'd0, M_AXI_AWLEN} + 32'd1) << 4);
                aw_hit = inj_berr_armed && (inj_berr_addr >= M_AXI_AWADDR) && (inj_berr_addr < aw_end_addr);
                if (aw_hit) begin
                    inj_berr_armed = 1'b0;
                    berr_inj_n = berr_inj_n + 1;
                end
                aw_q_addr[aw_q_tail] <= M_AXI_AWADDR;
                aw_q_len[aw_q_tail]  <= M_AXI_AWLEN;
                aw_q_berr[aw_q_tail] <= aw_hit;
                aw_q_tail            <= aw_q_tail + 4'd1;
                do_aw_push           = 1'b1;
            end

            if (w_fire) begin
                w_count = w_count + 1;
                if (aw_q_cnt == 5'd0) begin
                    $display("AXI ERR [%0s]: W beat arrived with no pending AW!", cur_label);
                    proto_errs = proto_errs + 1;
                end else begin
                    wr_cur_addr = aw_q_addr[aw_q_head] + ({24'd0, w_beat_idx} << 4);
                    wr_cur_len  = aw_q_len[aw_q_head];
                    wr_cur_berr = aw_q_berr[aw_q_head];

                    if (M_AXI_WLAST !== (w_beat_idx == wr_cur_len)) begin
                        $display("AXI ERR [%0s]: WLAST=%b at beat %0d, expected AWLEN=%0d",
                                 cur_label, M_AXI_WLAST, w_beat_idx, wr_cur_len);
                        proto_errs = proto_errs + 1;
                    end

                    // Byte-masked write to DDR
                    merged_w = ddr[wr_cur_addr[21:4]];
                    for (bi = 0; bi < 16; bi = bi + 1) begin
                        if (M_AXI_WSTRB[bi]) begin
                            merged_w[8*bi +: 8] = M_AXI_WDATA[8*bi +: 8];
                        end
                    end
                    ddr[wr_cur_addr[21:4]] <= merged_w;

                    if (w_beat_idx == wr_cur_len) begin
                        w_beat_idx         <= 8'd0;
                        aw_q_head          <= aw_q_head + 4'd1;
                        do_aw_pop          = 1'b1;
                        b_q_resp[b_q_tail] <= wr_cur_berr ? 2'b10 : 2'b00;
                        b_q_tail           <= b_q_tail + 4'd1;
                        do_b_push          = 1'b1;
                    end else begin
                        w_beat_idx <= w_beat_idx + 8'd1;
                    end
                end
            end

            // Drive B channel (hold stable until BREADY)
            if (!M_AXI_BVALID || b_fire) begin
                if (b_q_cnt != 5'd0 && (stall_pct == 0 || rand_pct(0) >= stall_pct)) begin
                    M_AXI_BVALID <= 1'b1;
                    M_AXI_BRESP  <= b_q_resp[b_q_head];
                    b_q_head     <= b_q_head + 4'd1;
                    do_b_pop     = 1'b1;
                end else begin
                    M_AXI_BVALID <= 1'b0;
                    M_AXI_BRESP  <= 2'b00;
                end
            end

            case ({do_aw_push, do_aw_pop})
                2'b10:   aw_q_cnt <= aw_q_cnt + 5'd1;
                2'b01:   aw_q_cnt <= aw_q_cnt - 5'd1;
                default: aw_q_cnt <= aw_q_cnt;
            endcase
            case ({do_b_push, do_b_pop})
                2'b10:   b_q_cnt <= b_q_cnt + 5'd1;
                2'b01:   b_q_cnt <= b_q_cnt - 5'd1;
                default: b_q_cnt <= b_q_cnt;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // Command runner task
    // ------------------------------------------------------------------------
    task automatic exec_cmd(
        input  [3:0]  f3,
        input  [31:0] f7,
        input  [31:0] r1,
        input  [31:0] r2,
        output [31:0] out_val,
        output        ok_flag
    );
        integer wc;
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
            wc = 0;
            while (!NPU_done && wc < 500000) begin
                @(posedge clk);
                #1;
                wc = wc + 1;
            end
            if (!NPU_done) begin
                $display("FAIL [%0s]: TIMEOUT after %0d cycles (f3=%x f7=%0d r1=%08x r2=%08x)",
                         cur_label, wc, f3, f7, r1, r2);
                errors  = errors + 1;
                out_val = 32'hDEAD_BEEF;
                ok_flag = 1'b0;
            end else begin
                out_val = NPU_out;
                ok_flag = 1'b1;
            end
            // Verify NPU_done deasserts cleanly on next cycle
            @(posedge clk);
            #1;
            if (NPU_done !== 1'b0) begin
                $display("FAIL [%0s]: NPU_done did not deassert cleanly!", cur_label);
                errors = errors + 1;
            end
        end
    endtask

    // TinyRISC-V style held-NPU_start handshake: keeps NPU_start HIGH until
    // the cycle after NPU_done is sampled HIGH. Ensures no double-accept!
    task automatic exec_cmd_hold(
        input  [3:0]  f3,
        input  [31:0] f7,
        input  [31:0] r1,
        input  [31:0] r2,
        output [31:0] out_val,
        output        ok_flag
    );
        integer wc;
        begin
            @(negedge clk);
            funct3_i  = f3;
            funct7_i  = f7;
            rs1_i     = r1;
            rs2_i     = r2;
            NPU_start = 1'b1;
            wc = 0;
            @(posedge clk);
            #1;
            while (!NPU_done && wc < 500000) begin
                @(posedge clk);
                #1;
                wc = wc + 1;
            end
            if (!NPU_done) begin
                $display("FAIL [%0s]: HOLD TIMEOUT after %0d cycles", cur_label, wc);
                errors  = errors + 1;
                out_val = 32'hDEAD_BEEF;
                ok_flag = 1'b0;
            end else begin
                out_val = NPU_out;
                ok_flag = 1'b1;
            end
            @(negedge clk);
            NPU_start = 1'b0;
            @(posedge clk);
            #1;
            if (NPU_done !== 1'b0) begin
                $display("FAIL [%0s]: HOLD NPU_done did not deassert cleanly!", cur_label);
                errors = errors + 1;
            end
        end
    endtask

    // Back-to-back NPU_start immediately on the cycle after NPU_done!
    task automatic run_b2b_test;
        reg [31:0] out1, out2;
        integer wc;
        begin
            // First cmd: scalar(1, 2, f7=3) = 6, held high until NPU_done
            @(negedge clk);
            funct3_i  = 4'd0;
            funct7_i  = 32'd3;
            rs1_i     = 32'd1;
            rs2_i     = 32'd2;
            NPU_start = 1'b1;
            wc = 0;
            @(posedge clk); #1;
            while (!NPU_done && wc < 100) begin @(posedge clk); #1; wc = wc + 1; end
            out1 = NPU_out;
            // Immediately change operands & keep NPU_start=1 on the very next cycle!
            @(negedge clk);
            funct3_i  = 4'd0;
            funct7_i  = 32'd5;
            rs1_i     = 32'd100;
            rs2_i     = 32'd200;
            NPU_start = 1'b1;
            wc = 0;
            @(posedge clk); #1;
            while (!NPU_done && wc < 100) begin @(posedge clk); #1; wc = wc + 1; end
            out2 = NPU_out;
            @(negedge clk);
            NPU_start = 1'b0;
            if (out1 !== 32'd6 || out2 !== 32'd305) begin
                $display("FAIL [%0s]: B2B got out1=%0d (exp 6) out2=%0d (exp 305)", cur_label, out1, out2);
                errors = errors + 1;
            end
        end
    endtask

    // ------------------------------------------------------------------------
    // Script interpreter
    // ------------------------------------------------------------------------
    integer fd, rc, wi, b_i;
    integer t_f3, t_f7, t_r1, t_r2, t_exp, t_mask;
    integer t_addr, t_len, t_eoff;
    reg [8*32-1:0]  tok;
    reg [8*256-1:0] path_ddr, path_exp, path_cmd;
    reg [31:0]      got_out;
    reg             got_ok;
    reg [31:0]      c_busy, c_rdb, c_rds, c_wrb;
    reg             c_ok;
    reg [7:0]       ddr_b, exp_b;
    integer         mism;
    integer         eff_x10;

    initial begin
        vecdir = ".";
        if (!$value$plusargs("vecdir=%s", vecdir)) begin
            vecdir = ".";
        end
        if ($value$plusargs("stall=%d", stall_pct)) begin
        end
        if ($value$plusargs("seed=%d", rng_seed)) begin
            rng_state = rng_seed;
        end

        // Pre-fill DDR with sentinel 0xA5
        for (wi = 0; wi < DDR_WORDS; wi = wi + 1) begin
            ddr[wi] = {16{8'hA5}};
        end
        for (wi = 0; wi < EXP_MAX; wi = wi + 1) begin
            exp_mem[wi] = 8'h00;
        end

        $sformat(path_ddr, "%0s/ddr_init.hex", vecdir);
        $sformat(path_exp, "%0s/exp_bytes.hex", vecdir);
        $sformat(path_cmd, "%0s/cmds.txt", vecdir);

        $display("NPU_TB: vecdir=%0s stall=%0d%% seed=%0d", vecdir, stall_pct, rng_seed);
        $readmemh(path_ddr, ddr);
        begin : load_exp
            integer efd, erc, eidx, eval;
            efd = $fopen(path_exp, "r");
            if (efd == 0) begin
                $display("FATAL: cannot open %0s", path_exp);
                $fatal(1);
            end
            eidx = 0;
            while (!$feof(efd) && eidx < EXP_MAX) begin
                erc = $fscanf(efd, "%x", eval);
                if (erc == 1) begin
                    exp_mem[eidx] = eval[7:0];
                    eidx = eidx + 1;
                end
            end
            $fclose(efd);
        end

        fd = $fopen(path_cmd, "r");
        if (fd == 0) begin
            $display("FATAL: cannot open %0s", path_cmd);
            $fatal(1);
        end

        // Reset sequence
        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        while (!$feof(fd)) begin
            tok = "";
            rc = $fscanf(fd, "%s", tok);
            if (rc == 1) begin
                if (tok == "LABEL") begin
                    rc = $fscanf(fd, "%s", cur_label);
                end else if (tok == "CMD") begin
                    rc = $fscanf(fd, "%x %x %x %x %x", t_f3, t_f7, t_r1, t_r2, t_exp);
                    exec_cmd(t_f3[3:0], t_f7, t_r1, t_r2, got_out, got_ok);
                    cmd_count = cmd_count + 1;
                    if (got_ok && got_out !== t_exp) begin
                        $display("FAIL [%0s]: cmd f3=%x f7=%0d r1=%08x r2=%08x got=%08x exp=%08x",
                                 cur_label, t_f3, t_f7, t_r1, t_r2, got_out, t_exp);
                        errors = errors + 1;
                    end
                end else if (tok == "CMD_HOLD") begin
                    rc = $fscanf(fd, "%x %x %x %x %x", t_f3, t_f7, t_r1, t_r2, t_exp);
                    exec_cmd_hold(t_f3[3:0], t_f7, t_r1, t_r2, got_out, got_ok);
                    cmd_count = cmd_count + 1;
                    if (got_ok && got_out !== t_exp) begin
                        $display("FAIL [%0s]: cmd_hold f3=%x f7=%0d got=%08x exp=%08x",
                                 cur_label, t_f3, t_f7, got_out, t_exp);
                        errors = errors + 1;
                    end
                end else if (tok == "B2B_TEST") begin
                    run_b2b_test();
                    cmd_count = cmd_count + 1;
                end else if (tok == "CMD_MASK") begin
                    rc = $fscanf(fd, "%x %x %x %x %x %x", t_f3, t_f7, t_r1, t_r2, t_exp, t_mask);
                    exec_cmd(t_f3[3:0], t_f7, t_r1, t_r2, got_out, got_ok);
                    cmd_count = cmd_count + 1;
                    if (got_ok && ((got_out & t_mask) !== (t_exp & t_mask))) begin
                        $display("FAIL [%0s]: cmd_mask got=%08x exp=%08x mask=%08x",
                                 cur_label, got_out, t_exp, t_mask);
                        errors = errors + 1;
                    end
                end else if (tok == "CMD_PERF") begin
                    rc = $fscanf(fd, "%x %x %x %x %x", t_f3, t_f7, t_r1, t_r2, t_exp);
                    exec_cmd(4'd7, 32'd66, 32'd0, 32'd0, c_busy, c_ok); // CLEAR_COUNTERS
                    exec_cmd(t_f3[3:0], t_f7, t_r1, t_r2, got_out, got_ok);
                    cmd_count = cmd_count + 1;
                    if (got_ok && got_out !== t_exp) begin
                        $display("FAIL [%0s]: cmd_perf got=%08x exp=%08x", cur_label, got_out, t_exp);
                        errors = errors + 1;
                    end
                    exec_cmd(4'd7, 32'd65, 32'd0, 32'd0, c_busy, c_ok);
                    exec_cmd(4'd7, 32'd65, 32'd1, 32'd0, c_rdb,  c_ok);
                    exec_cmd(4'd7, 32'd65, 32'd2, 32'd0, c_rds,  c_ok);
                    exec_cmd(4'd7, 32'd65, 32'd3, 32'd0, c_wrb,  c_ok);
                    if ((c_rdb + c_rds) > 0) begin
                        eff_x10 = (c_rdb * 1000) / (c_rdb + c_rds);
                    end else begin
                        eff_x10 = 1000;
                    end
                    $display("PERF [%0s]: busy=%0d rd_beats=%0d rd_stalls=%0d wr_beats=%0d rd_eff=%0d.%0d%%",
                             cur_label, c_busy, c_rdb, c_rds, c_wrb, eff_x10 / 10, eff_x10 % 10);
                end else if (tok == "INJECT_RERR") begin
                    rc = $fscanf(fd, "%x", t_addr);
                    inj_rerr_armed = 1'b1;
                    inj_rerr_addr  = t_addr;
                end else if (tok == "INJECT_BERR") begin
                    rc = $fscanf(fd, "%x", t_addr);
                    inj_berr_armed = 1'b1;
                    inj_berr_addr  = t_addr;
                end else if (tok == "CHECK_DDR") begin
                    rc = $fscanf(fd, "%x %x %x", t_addr, t_len, t_eoff);
                    check_count = check_count + 1;
                    mism = 0;
                    for (b_i = 0; b_i < t_len; b_i = b_i + 1) begin
                        ddr_b = ddr[(t_addr + b_i) >> 4][8 * ((t_addr + b_i) & 15) +: 8];
                        exp_b = exp_mem[t_eoff + b_i];
                        if (ddr_b !== exp_b) begin
                            if (mism < 8) begin
                                $display("FAIL [%0s]: DDR mismatch @ %08x (+%0d): got=%02x exp=%02x",
                                         cur_label, t_addr + b_i, b_i, ddr_b, exp_b);
                            end
                            mism = mism + 1;
                        end
                    end
                    if (mism > 0) begin
                        $display("FAIL [%0s]: %0d/%0d byte mismatches in CHECK_DDR @ %08x",
                                 cur_label, mism, t_len, t_addr);
                        errors = errors + 1;
                    end
                end else if (tok != "") begin
                    $display("FATAL: unknown token '%0s' in cmds.txt", tok);
                    $fatal(1);
                end
            end
        end
        $fclose(fd);

        // Verify all injected errors actually fired
        if (inj_rerr_armed) begin
            $display("FAIL: unused INJECT_RERR @ %08x", inj_rerr_addr);
            errors = errors + 1;
        end
        if (inj_berr_armed) begin
            $display("FAIL: unused INJECT_BERR @ %08x", inj_berr_addr);
            errors = errors + 1;
        end

        // Final summary
        $display("============================================================");
        $display("NPU_TB SUMMARY (stall=%0d%%, seed=%0d):", stall_pct, rng_seed);
        $display("  cmds=%0d  mem_checks=%0d  AR=%0d  R=%0d  AW=%0d  W=%0d",
                 cmd_count, check_count, ar_count, r_count, aw_count, w_count);
        $display("  rerr_injected=%0d  berr_injected=%0d", rerr_inj_n, berr_inj_n);
        $display("  data_errors=%0d  axi_proto_errors=%0d", errors, proto_errs);
        $display("============================================================");

        if (errors == 0 && proto_errs == 0) begin
            $display("ALL NPU RTL TESTS PASSED");
            $finish;
        end else begin
            $display("NPU RTL TESTS FAILED");
            $fatal(1);
        end
    end

endmodule
