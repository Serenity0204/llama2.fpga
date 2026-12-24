# Unifies the entire SoC onto a single synchronous clock domain:
# mig_7series_0/ui_clk (81.25 MHz, period = 12.308 ns).
# Sourced by build_SoC.tcl with MMIO.bd open; safe to run repeatedly.

set npu_ip [get_ips -quiet -filter {NAME =~ MMIO_NPU_0*}]
if {[llength $npu_ip] > 0} {
    # Pick up the new single-clock ports and interface metadata of NPU.v.
    update_module_reference $npu_ip
}

# Remove NPU_0/aclk and NPU_0/aresetn references if still present in any net
foreach dead_pin {NPU_0/aclk NPU_0/aresetn} {
    set p [get_bd_pins -quiet $dead_pin]
    if {[llength $p] > 0} {
        error ">> \[TCL\] Unexpected legacy pin $dead_pin still exists on NPU_0 after update_module_reference"
    }
}

# Disconnect clk_wiz_0/clk_out2 from every load and disable CLKOUT2.
set cw_out2 [get_bd_pins -quiet clk_wiz_0/clk_out2]
if {[llength $cw_out2] > 0} {
    set cw_net [get_bd_nets -quiet -of_objects $cw_out2]
    if {[llength $cw_net] > 0} {
        disconnect_bd_net $cw_net $cw_out2
        puts ">> \[TCL\] Disconnected clk_wiz_0/clk_out2 from net $cw_net"
    }
}
# Ensure CLKOUT1 stays 200 MHz for MIG and disable unused CLKOUT2.
set_property -dict [list \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} \
    CONFIG.CLKOUT2_USED {false} \
    CONFIG.NUM_OUT_CLKS {1} \
] [get_bd_cells clk_wiz_0]

# Remove smartconnect_0's second clock domain (single synchronous clock).
set sc_aclk1 [get_bd_pins -quiet smartconnect_0/aclk1]
if {[llength $sc_aclk1] > 0} {
    set sc_net [get_bd_nets -quiet -of_objects $sc_aclk1]
    if {[llength $sc_net] > 0} {
        disconnect_bd_net $sc_net $sc_aclk1
    }
}
set_property CONFIG.NUM_CLKS {1} [get_bd_cells smartconnect_0]

# Helper: move a BD pin or port cleanly onto ui_clk.
proc unify_to_ui_clk {obj_kind obj_name ui_clk_pin} {
    if {$obj_kind eq "port"} {
        set obj [get_bd_ports $obj_name]
    } else {
        set obj [get_bd_pins $obj_name]
    }
    if {[llength $obj] == 0} {
        error ">> \[TCL\] Clock target $obj_kind $obj_name not found in MMIO.bd"
    }
    set old_net [get_bd_nets -quiet -of_objects $obj]
    set ui_net  [get_bd_nets -quiet -of_objects $ui_clk_pin]
    if {[llength $old_net] > 0 && $old_net eq $ui_net} {
        return
    }
    if {[llength $old_net] > 0} {
        disconnect_bd_net $old_net $obj
    }
    connect_bd_net $ui_clk_pin $obj
    puts ">> \[TCL\] connected mig_7series_0/ui_clk -> $obj_name"
}

set ui_clk_pin [get_bd_pins mig_7series_0/ui_clk]

unify_to_ui_clk port sys_clk                      $ui_clk_pin
unify_to_ui_clk pin  CPU_0/clk                    $ui_clk_pin
unify_to_ui_clk pin  NPU_0/clk                    $ui_clk_pin
unify_to_ui_clk pin  dcache_axiBus_bridge_0/aclk  $ui_clk_pin
unify_to_ui_clk pin  icache_axiBus_bridge_0/aclk  $ui_clk_pin
unify_to_ui_clk pin  jtag_axi_0/aclk              $ui_clk_pin
unify_to_ui_clk pin  axi_uartlite_0/s_axi_aclk    $ui_clk_pin
unify_to_ui_clk pin  axi_interconnect_0/ACLK      $ui_clk_pin
unify_to_ui_clk pin  axi_interconnect_0/S00_ACLK  $ui_clk_pin
unify_to_ui_clk pin  axi_interconnect_0/M00_ACLK  $ui_clk_pin
unify_to_ui_clk pin  smartconnect_0/aclk          $ui_clk_pin
unify_to_ui_clk pin  cpu_psr/slowest_sync_clk     $ui_clk_pin
unify_to_ui_clk pin  mig_psr_0/slowest_sync_clk   $ui_clk_pin

# Verify NPU_0/rst_n is connected to the same active-low reset as CPU_0/rst_n.
set npu_rst_net [get_bd_nets -quiet -of_objects [get_bd_pins NPU_0/rst_n]]
set cpu_rst_net [get_bd_nets -quiet -of_objects [get_bd_pins CPU_0/rst_n]]
if {[llength $npu_rst_net] == 0} {
    connect_bd_net [get_bd_pins util_vector_logic_1/Res] [get_bd_pins NPU_0/rst_n]
    set npu_rst_net [get_bd_nets -quiet -of_objects [get_bd_pins NPU_0/rst_n]]
    puts ">> \[TCL\] connected util_vector_logic_1/Res -> NPU_0/rst_n"
}
if {$npu_rst_net ne $cpu_rst_net} {
    error ">> \[TCL\] NPU_0/rst_n ($npu_rst_net) does not match CPU_0/rst_n ($cpu_rst_net)"
}

# Remove any dangling clock net left behind from clk_wiz_0/clk_out2.
foreach n [get_bd_nets -quiet] {
    if {[llength [get_bd_pins -quiet -of_objects $n]] == 0 && [llength [get_bd_ports -quiet -of_objects $n]] == 0} {
        delete_bd_objs $n
    }
}

# Validate and assert clock-domain unification!
validate_bd_design

set sc_num_clks [get_property CONFIG.NUM_CLKS [get_bd_cells smartconnect_0]]
if {$sc_num_clks != 1} {
    error ">> \[TCL\] smartconnect_0 CONFIG.NUM_CLKS=$sc_num_clks, expected 1"
}
puts ">> \[TCL\] smartconnect_0 CONFIG.NUM_CLKS = $sc_num_clks"

set ref_domain [get_property CONFIG.CLK_DOMAIN [get_bd_intf_pins mig_7series_0/S_AXI]]
if {![string match "*ui_clk*" $ref_domain]} {
    error ">> \[TCL\] mig_7series_0/S_AXI CLK_DOMAIN='$ref_domain', expected *ui_clk*"
}

foreach intf {
    NPU_0/M_AXI
    dcache_axiBus_bridge_0/M_AXI
    icache_axiBus_bridge_0/M_AXI
    jtag_axi_0/M_AXI
    mig_7series_0/S_AXI
} {
    set dom [get_property CONFIG.CLK_DOMAIN [get_bd_intf_pins $intf]]
    puts ">> \[TCL\] $intf CLK_DOMAIN = $dom"
    if {$dom ne $ref_domain} {
        error ">> \[TCL\] Clock domain mismatch on $intf: '$dom' vs '$ref_domain'"
    }
}

set uart_clk [get_property CONFIG.C_S_AXI_ACLK_FREQ_HZ [get_bd_cells axi_uartlite_0]]
puts ">> \[TCL\] axi_uartlite_0 C_S_AXI_ACLK_FREQ_HZ = $uart_clk (baud = [get_property CONFIG.C_BAUDRATE [get_bd_cells axi_uartlite_0]])"
if {$uart_clk < 81000000 || $uart_clk > 81500000} {
    error ">> \[TCL\] Unexpected axi_uartlite_0 C_S_AXI_ACLK_FREQ_HZ=$uart_clk"
}
