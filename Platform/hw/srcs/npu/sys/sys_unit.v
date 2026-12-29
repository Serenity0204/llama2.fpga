`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// System control & DMA unit (funct3 = 7):
//   op 0: INFO            -> {16'h4E06, 8'(NVEC), 8'(ACT_KB)} = 32'h4E06_0840
//   op 1: COUNTER         -> rs1[1:0]: 0=busy, 1=rd_beats, 2=rd_stalls, 3=wr_beats
//   op 2: CLEAR_COUNTERS  -> clear all 4 performance counters
//   op 3: DMA_LOAD        -> copy DDR (rs1) -> act_sram (rs2[15:0]), bytes=rs2[31:16]
//   op 4: DMA_STORE       -> copy act_sram (rs2[15:0]) -> DDR (rs1), bytes=rs2[31:16]
//   op 5: WAIT            -> handled by npu_dispatcher (no-op OK here)
//////////////////////////////////////////////////////////////////////////////////

module sys_unit #(
    parameter integer NVEC   = 8,
    parameter integer ACT_KB = 64,
    parameter integer ACT_AW = 12
) (
    input  wire              clk,
    input  wire              rst_n,

    // Dispatch interface
    input  wire              start_i,
    input  wire [5:0]        op_i,
    input  wire [31:0]       rs1_i,
    input  wire [31:0]       rs2_i,
    output reg               done_o,
    output reg  [31:0]       result_o,

    // Performance counters
    output reg               cnt_clear_o,
    input  wire [31:0]       cnt_busy_i,
    input  wire [31:0]       cnt_rd_beats_i,
    input  wire [31:0]       cnt_rd_stalls_i,
    input  wire [31:0]       cnt_wr_beats_i,

    // Read DMA interface
    output reg               rd_cmd_valid_o,
    input  wire              rd_cmd_ready_i,
    output reg  [31:0]       rd_cmd_addr_o,
    output reg  [23:0]       rd_cmd_row_beats_o,
    output wire [31:0]       rd_cmd_row_stride_o,
    output wire [15:0]       rd_cmd_num_rows_o,
    input  wire              rd_out_valid_i,
    input  wire [127:0]      rd_out_data_i,
    output wire              rd_out_ready_o,
    input  wire              rd_busy_i,
    input  wire              rd_err_i,

    // Write DMA interface
    output reg               wr_cmd_valid_o,
    input  wire              wr_cmd_ready_i,
    output reg  [31:0]       wr_cmd_addr_o,
    output reg  [23:0]       wr_cmd_total_beats_o,
    output wire              wr_in_valid_o,
    input  wire              wr_in_ready_i,
    output wire [127:0]      wr_in_data_o,
    output wire [15:0]       wr_in_strb_o,
    input  wire              wr_busy_i,
    input  wire              wr_err_i,

    // Activation SRAM interface
    output reg               sram_wr_en_o,
    output reg  [ACT_AW-1:0] sram_wr_addr_o,
    output reg  [127:0]      sram_wr_data_o,
    output wire [15:0]       sram_wr_strb_o,
    output wire              sram_rd_en_o,
    output wire [ACT_AW-1:0] sram_rd_addr_o,
    input  wire [127:0]      sram_rd_data_i
);

    localparam [5:0] OP_INFO   = 6'd0;
    localparam [5:0] OP_CNT    = 6'd1;
    localparam [5:0] OP_CLEAR  = 6'd2;
    localparam [5:0] OP_LOAD   = 6'd3;
    localparam [5:0] OP_STORE  = 6'd4;
    localparam [5:0] OP_WAIT   = 6'd5;

    localparam [31:0] STATUS_OK   = 32'd0;
    localparam [31:0] STATUS_BAD  = {2'd1, 30'd0};
    localparam [31:0] STATUS_ERR  = {2'd2, 30'd0};
    localparam [31:0] INFO_WORD   = {16'h4E06, NVEC[7:0], ACT_KB[7:0]};
    localparam integer ACT_BYTES  = ACT_KB * 1024;

    localparam [2:0] ST_IDLE       = 3'd0;
    localparam [2:0] ST_LD_CMD     = 3'd1;
    localparam [2:0] ST_LD_STREAM  = 3'd2;
    localparam [2:0] ST_ST_CMD     = 3'd3;
    localparam [2:0] ST_ST_STREAM  = 3'd4;
    localparam [2:0] ST_ST_WAIT    = 3'd5;

    reg [2:0]        state;
    reg [31:0]       ddr_addr_r;
    reg [ACT_AW-1:0] act_idx_r;
    reg [12:0]       beats_rem_r;
    reg [12:0]       total_beats_r;

    // Store pipeline: 1-cycle BRAM read -> buffered beat into axi_wr_dma
    reg              st_buf_valid;
    reg [127:0]      st_buf_data;
    reg              st_rd_pending;

    assign rd_cmd_row_stride_o = 32'd0;
    assign rd_cmd_num_rows_o   = 16'd1;
    assign rd_out_ready_o      = (state == ST_LD_STREAM);
    assign sram_wr_strb_o      = 16'hFFFF;

    assign wr_in_valid_o       = (state == ST_ST_STREAM) && st_buf_valid;
    assign wr_in_data_o        = st_buf_data;
    assign wr_in_strb_o        = 16'hFFFF;

    // Issue SRAM read whenever buffer is empty (or being consumed) and no read is in flight
    wire st_buf_consume = st_buf_valid && wr_in_ready_i;
    wire st_issue_rd    = (state == ST_ST_STREAM) && (beats_rem_r != 13'd0) &&
                          !st_rd_pending && (!st_buf_valid || st_buf_consume);

    assign sram_rd_en_o   = st_issue_rd;
    assign sram_rd_addr_o = act_idx_r;

    // Address/size validation helper signals for DMA_LOAD / DMA_STORE
    wire [15:0] req_act_addr = rs2_i[15:0];
    wire [15:0] req_bytes    = rs2_i[31:16];
    wire [16:0] req_end      = {1'b0, req_act_addr} + {1'b0, req_bytes};
    wire        dma_cfg_ok   = (rs1_i[3:0] == 4'd0) &&
                               (req_act_addr[3:0] == 4'd0) &&
                               (req_bytes[3:0] == 4'd0) &&
                               (req_bytes != 16'd0) &&
                               (req_end <= ACT_BYTES[16:0]);

    // Counter mux
    reg [31:0] cnt_val;
    always @(*) begin
        case (rs1_i[1:0])
            2'd0:    cnt_val = cnt_busy_i;
            2'd1:    cnt_val = cnt_rd_beats_i;
            2'd2:    cnt_val = cnt_rd_stalls_i;
            default: cnt_val = cnt_wr_beats_i;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state                <= ST_IDLE;
            done_o               <= 1'b0;
            result_o             <= 32'd0;
            cnt_clear_o          <= 1'b0;
            rd_cmd_valid_o       <= 1'b0;
            rd_cmd_addr_o        <= 32'd0;
            rd_cmd_row_beats_o   <= 24'd0;
            wr_cmd_valid_o       <= 1'b0;
            wr_cmd_addr_o        <= 32'd0;
            wr_cmd_total_beats_o <= 24'd0;
            sram_wr_en_o         <= 1'b0;
            sram_wr_addr_o       <= {ACT_AW{1'b0}};
            sram_wr_data_o       <= 128'd0;
            ddr_addr_r           <= 32'd0;
            act_idx_r            <= {ACT_AW{1'b0}};
            beats_rem_r          <= 13'd0;
            total_beats_r        <= 13'd0;
            st_buf_valid         <= 1'b0;
            st_buf_data          <= 128'd0;
            st_rd_pending        <= 1'b0;
        end else begin
            done_o       <= 1'b0;
            cnt_clear_o  <= 1'b0;
            sram_wr_en_o <= 1'b0;

            case (state)
                ST_IDLE: begin
                    rd_cmd_valid_o <= 1'b0;
                    wr_cmd_valid_o <= 1'b0;
                    st_buf_valid   <= 1'b0;
                    st_rd_pending  <= 1'b0;

                    if (start_i) begin
                        case (op_i)
                            OP_INFO: begin
                                done_o   <= 1'b1;
                                result_o <= INFO_WORD;
                            end
                            OP_CNT: begin
                                done_o   <= 1'b1;
                                result_o <= {2'd0, cnt_val[29:0]};
                            end
                            OP_CLEAR: begin
                                cnt_clear_o <= 1'b1;
                                done_o      <= 1'b1;
                                result_o    <= STATUS_OK;
                            end
                            OP_LOAD: begin
                                if (!dma_cfg_ok) begin
                                    done_o   <= 1'b1;
                                    result_o <= STATUS_BAD;
                                end else begin
                                    ddr_addr_r    <= rs1_i;
                                    act_idx_r     <= req_act_addr[ACT_AW+3:4];
                                    beats_rem_r   <= {1'b0, req_bytes[15:4]};
                                    total_beats_r <= {1'b0, req_bytes[15:4]};
                                    state         <= ST_LD_CMD;
                                end
                            end
                            OP_STORE: begin
                                if (!dma_cfg_ok) begin
                                    done_o   <= 1'b1;
                                    result_o <= STATUS_BAD;
                                end else begin
                                    ddr_addr_r    <= rs1_i;
                                    act_idx_r     <= req_act_addr[ACT_AW+3:4];
                                    beats_rem_r   <= {1'b0, req_bytes[15:4]};
                                    total_beats_r <= {1'b0, req_bytes[15:4]};
                                    state         <= ST_ST_CMD;
                                end
                            end
                            OP_WAIT: begin
                                done_o   <= 1'b1;
                                result_o <= STATUS_OK;
                            end
                            default: begin
                                done_o   <= 1'b1;
                                result_o <= STATUS_BAD;
                            end
                        endcase
                    end
                end

                ST_LD_CMD: begin
                    if (!rd_cmd_valid_o) begin
                        rd_cmd_valid_o     <= 1'b1;
                        rd_cmd_addr_o      <= ddr_addr_r;
                        rd_cmd_row_beats_o <= {11'd0, total_beats_r};
                    end else if (rd_cmd_ready_i) begin
                        rd_cmd_valid_o <= 1'b0;
                        state          <= ST_LD_STREAM;
                    end
                end

                ST_LD_STREAM: begin
                    if (rd_out_valid_i) begin
                        sram_wr_en_o   <= 1'b1;
                        sram_wr_addr_o <= act_idx_r;
                        sram_wr_data_o <= rd_out_data_i;
                        act_idx_r      <= act_idx_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                        beats_rem_r    <= beats_rem_r - 13'd1;
                    end
                    if (beats_rem_r == 13'd0 && !rd_busy_i) begin
                        done_o   <= 1'b1;
                        result_o <= rd_err_i ? STATUS_ERR : STATUS_OK;
                        state    <= ST_IDLE;
                    end
                end

                ST_ST_CMD: begin
                    if (!wr_cmd_valid_o) begin
                        wr_cmd_valid_o       <= 1'b1;
                        wr_cmd_addr_o        <= ddr_addr_r;
                        wr_cmd_total_beats_o <= {11'd0, total_beats_r};
                    end else if (wr_cmd_ready_i) begin
                        wr_cmd_valid_o <= 1'b0;
                        state          <= ST_ST_STREAM;
                    end
                end

                ST_ST_STREAM: begin
                    if (st_buf_consume) begin
                        st_buf_valid <= 1'b0;
                    end
                    if (st_rd_pending) begin
                        st_buf_valid  <= 1'b1;
                        st_buf_data   <= sram_rd_data_i;
                        st_rd_pending <= 1'b0;
                    end
                    if (st_issue_rd) begin
                        st_rd_pending <= 1'b1;
                        act_idx_r     <= act_idx_r + {{(ACT_AW-1){1'b0}}, 1'b1};
                        beats_rem_r   <= beats_rem_r - 13'd1;
                    end
                    if (beats_rem_r == 13'd0 && !st_rd_pending && !st_buf_valid) begin
                        state <= ST_ST_WAIT;
                    end
                end

                ST_ST_WAIT: begin
                    if (!wr_busy_i) begin
                        done_o   <= 1'b1;
                        result_o <= wr_err_i ? STATUS_ERR : STATUS_OK;
                        state    <= ST_IDLE;
                    end
                end

                default: begin
                    state <= ST_IDLE;
                end
            endcase
        end
    end

endmodule
