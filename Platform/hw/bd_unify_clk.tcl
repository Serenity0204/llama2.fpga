# Configures the SoC for dual-clock operation:
#   - clk_wiz_0/clk_out1 (200 MHz) -> mig_7series_0/{clk_ref_i,sys_clk_i}
#   - clk_wiz_0/clk_out2 ($cpu_freq_mhz MHz from PLATFORM_CLOCK_HZ) -> CPU, NPU, caches, UART, smartconnect_0/aclk
#   - mig_7series_0/ui_clk (100 MHz w/ mig_a.prj, 81.25 MHz w/ mig_b.prj) -> mig_psr_0, smartconnect_0/aclk1
# Sourced by build_SoC.tcl with MMIO.bd open; safe to run repeatedly.

set _bd_script_dir [file normalize [file dirname [info script]]]
set _bd_root_dir   [file normalize "$_bd_script_dir/.."]

if {![info exists cpu_freq_hz]} {
    set _cfg_file [file normalize "$_bd_root_dir/sw/common/PlatformConfig.hpp"]
    if {[file exists $_cfg_file]} {
        set _fp [open $_cfg_file r]
        while {[gets $_fp _line] >= 0} {
            if {[regexp {^\s*#define\s+PLATFORM_CLOCK_HZ\s+([0-9]+)u?} $_line _match _val]} {
                set cpu_freq_hz $_val
                break
            }
        }
        close $_fp
    }
    if {![info exists cpu_freq_hz]} {
        error ">> \[TCL\] Could not parse PLATFORM_CLOCK_HZ from $_cfg_file"
    }
}
if {![info exists cpu_freq_mhz]} {
    set cpu_freq_mhz [format "%.3f" [expr {$cpu_freq_hz / 1000000.0}]]
}
if {![info exists mig_prj]} {
    if {[info exists ::env(MIG_PRJ)] && $::env(MIG_PRJ) ne ""} {
        set mig_prj $::env(MIG_PRJ)
    } else {
        set mig_prj "mig_a.prj"
    }
}

puts ">> \[TCL\] Configuring MMIO.bd: CPU/NPU = $cpu_freq_hz Hz ($cpu_freq_mhz MHz), MIG_PRJ = $mig_prj"

# 1. Refresh both NPU_0 and CPU_0 module references so updated ports & AXI
#    interface parameters (e.g. NUM_READ_OUTSTANDING=16, MAX_BURST_LENGTH=256)
#    are picked up cleanly.
set npu_ip [get_ips -quiet -filter {NAME =~ MMIO_NPU_0*}]
if {[llength $npu_ip] > 0} {
    puts ">> \[TCL\] Refreshing module reference: $npu_ip"
    update_module_reference $npu_ip
}
set cpu_ip [get_ips -quiet -filter {NAME =~ MMIO_CPU_0*}]
if {[llength $cpu_ip] > 0} {
    puts ">> \[TCL\] Refreshing module reference: $cpu_ip"
    update_module_reference $cpu_ip
}

# Ensure legacy dual-clock pins on NPU_0 are gone.
foreach dead_pin {NPU_0/aclk NPU_0/aresetn} {
    set p [get_bd_pins -quiet $dead_pin]
    if {[llength $p] > 0} {
        error ">> \[TCL\] Unexpected legacy pin $dead_pin still exists on NPU_0 after update_module_reference"
    }
}

# 2. Configure MIG XML input file (mig_a.prj = 100 MHz ui_clk / 800 MT/s DDR3,
#    mig_b.prj = 81.25 MHz ui_clk / 650 MT/s DDR3).
set mig_cell [get_bd_cells mig_7series_0]
set cur_mig_prj [get_property CONFIG.XML_INPUT_FILE $mig_cell]
if {$cur_mig_prj ne $mig_prj} {
    puts ">> \[TCL\] Updating mig_7series_0 CONFIG.XML_INPUT_FILE: $cur_mig_prj -> $mig_prj"
    set_property CONFIG.XML_INPUT_FILE $mig_prj $mig_cell
} else {
    puts ">> \[TCL\] mig_7series_0 CONFIG.XML_INPUT_FILE already $mig_prj"
}

# 3. Configure clk_wiz_0:
#    CLKOUT1 = 200.000 MHz -> MIG ref/sys clk
#    CLKOUT2 = $cpu_freq_mhz MHz -> CPU, NPU, caches, UART, smartconnect_0/aclk
set_property -dict [list \
    CONFIG.NUM_OUT_CLKS {2} \
    CONFIG.CLKOUT2_USED {true} \
    CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} \
    CONFIG.CLKOUT2_REQUESTED_OUT_FREQ $cpu_freq_mhz \
] [get_bd_cells clk_wiz_0]

# 4. Configure smartconnect_0 for dual-clock AXI CDC (aclk = clk_out2, aclk1 = ui_clk).
set_property CONFIG.NUM_CLKS {2} [get_bd_cells smartconnect_0]

# Helper: move a BD pin or port cleanly onto a target clock pin.
proc connect_to_clk {obj_kind obj_name clk_pin} {
    if {$obj_kind eq "port"} {
        set obj [get_bd_ports $obj_name]
    } else {
        set obj [get_bd_pins $obj_name]
    }
    if {[llength $obj] == 0} {
        error ">> \[TCL\] Clock target $obj_kind $obj_name not found in MMIO.bd"
    }
    set old_net [get_bd_nets -quiet -of_objects $obj]
    set tgt_net [get_bd_nets -quiet -of_objects $clk_pin]
    if {[llength $old_net] > 0 && [llength $tgt_net] > 0 && $old_net eq $tgt_net} {
        return
    }
    if {[llength $old_net] > 0} {
        disconnect_bd_net $old_net $obj
    }
    connect_bd_net $clk_pin $obj
    puts ">> \[TCL\] connected [get_property NAME $clk_pin] -> $obj_name"
}

set cpu_clk_pin [get_bd_pins clk_wiz_0/clk_out2]
set ui_clk_pin  [get_bd_pins mig_7series_0/ui_clk]

# 5. Connect all CPU/NPU/peripheral clocks to clk_wiz_0/clk_out2.
connect_to_clk port sys_clk                      $cpu_clk_pin
connect_to_clk pin  CPU_0/clk                    $cpu_clk_pin
connect_to_clk pin  NPU_0/clk                    $cpu_clk_pin
connect_to_clk pin  dcache_axiBus_bridge_0/aclk  $cpu_clk_pin
connect_to_clk pin  icache_axiBus_bridge_0/aclk  $cpu_clk_pin
connect_to_clk pin  jtag_axi_0/aclk              $cpu_clk_pin
connect_to_clk pin  axi_uartlite_0/s_axi_aclk    $cpu_clk_pin
connect_to_clk pin  axi_interconnect_0/ACLK      $cpu_clk_pin
connect_to_clk pin  axi_interconnect_0/S00_ACLK  $cpu_clk_pin
connect_to_clk pin  axi_interconnect_0/M00_ACLK  $cpu_clk_pin
connect_to_clk pin  smartconnect_0/aclk          $cpu_clk_pin
connect_to_clk pin  cpu_psr/slowest_sync_clk     $cpu_clk_pin

# 6. Keep MIG side on mig_7series_0/ui_clk.
connect_to_clk pin  smartconnect_0/aclk1         $ui_clk_pin
connect_to_clk pin  mig_psr_0/slowest_sync_clk   $ui_clk_pin

set mig_rst_net [get_bd_nets -quiet -of_objects [get_bd_pins mig_7series_0/aresetn]]
set psr_rst_net [get_bd_nets -quiet -of_objects [get_bd_pins mig_psr_0/peripheral_aresetn]]
if {$mig_rst_net eq "" || $mig_rst_net ne $psr_rst_net} {
    if {$mig_rst_net ne ""} {
        disconnect_bd_net $mig_rst_net [get_bd_pins mig_7series_0/aresetn]
    }
    connect_bd_net [get_bd_pins mig_psr_0/peripheral_aresetn] [get_bd_pins mig_7series_0/aresetn]
    puts ">> \[TCL\] connected mig_psr_0/peripheral_aresetn -> mig_7series_0/aresetn"
}

# Keep CPU_0/rst_n and NPU_0/rst_n on the same active-low reset (util_vector_logic_1/Res).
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

# Explicitly update axi_uartlite_0's C_S_AXI_ACLK_FREQ_HZ (previously user-pinned to 81247969).
set_property CONFIG.C_S_AXI_ACLK_FREQ_HZ $cpu_freq_hz [get_bd_cells axi_uartlite_0]

# Remove any dangling nets left behind from re-clocking.
foreach n [get_bd_nets -quiet] {
    if {[llength [get_bd_pins -quiet -of_objects $n]] == 0 && [llength [get_bd_ports -quiet -of_objects $n]] == 0} {
        delete_bd_objs $n
    }
}

# 7. Validate and assert clock domains, AXI parameters, and UART frequency!
validate_bd_design

set clk1_freq [get_property CONFIG.FREQ_HZ [get_bd_pins clk_wiz_0/clk_out1]]
set clk2_freq [get_property CONFIG.FREQ_HZ [get_bd_pins clk_wiz_0/clk_out2]]
set ui_freq   [get_property CONFIG.FREQ_HZ [get_bd_pins mig_7series_0/ui_clk]]
set cpu_domain [get_property CONFIG.CLK_DOMAIN [get_bd_pins clk_wiz_0/clk_out2]]
set mig_domain [get_property CONFIG.CLK_DOMAIN [get_bd_pins mig_7series_0/ui_clk]]

puts ">> \[TCL\] clk_wiz_0/clk_out1 FREQ_HZ = $clk1_freq (DOMAIN = [get_property CONFIG.CLK_DOMAIN [get_bd_pins clk_wiz_0/clk_out1]])"
puts ">> \[TCL\] clk_wiz_0/clk_out2 FREQ_HZ = $clk2_freq (DOMAIN = $cpu_domain)"
puts ">> \[TCL\] mig_7series_0/ui_clk FREQ_HZ = $ui_freq (DOMAIN = $mig_domain)"

set sc_num_clks [get_property CONFIG.NUM_CLKS [get_bd_cells smartconnect_0]]
puts ">> \[TCL\] smartconnect_0 CONFIG.NUM_CLKS = $sc_num_clks"
if {$sc_num_clks != 2} {
    error ">> \[TCL\] smartconnect_0 CONFIG.NUM_CLKS=$sc_num_clks, expected 2"
}

foreach intf {
    CPU_0/m_axi_lite
    NPU_0/M_AXI
    dcache_axiBus_bridge_0/M_AXI
    icache_axiBus_bridge_0/M_AXI
    jtag_axi_0/M_AXI
} {
    set dom [get_property CONFIG.CLK_DOMAIN [get_bd_intf_pins $intf]]
    puts ">> \[TCL\] $intf CLK_DOMAIN = $dom"
    if {$dom ne $cpu_domain} {
        error ">> \[TCL\] Clock domain mismatch on $intf: '$dom' vs '$cpu_domain'"
    }
}

set mig_s_dom [get_property CONFIG.CLK_DOMAIN [get_bd_intf_pins mig_7series_0/S_AXI]]
puts ">> \[TCL\] mig_7series_0/S_AXI CLK_DOMAIN = $mig_s_dom"
if {$mig_s_dom ne $mig_domain} {
    error ">> \[TCL\] mig_7series_0/S_AXI CLK_DOMAIN='$mig_s_dom', expected '$mig_domain'"
}

foreach intf {NPU_0/M_AXI smartconnect_0/S02_AXI smartconnect_0/M00_AXI mig_7series_0/S_AXI} {
    set p_obj [get_bd_intf_pins $intf]
    set nro [get_property -quiet CONFIG.NUM_READ_OUTSTANDING $p_obj]
    set nwo [get_property -quiet CONFIG.NUM_WRITE_OUTSTANDING $p_obj]
    set mbl [get_property -quiet CONFIG.MAX_BURST_LENGTH $p_obj]
    puts ">> \[TCL\] $intf AXI: NUM_READ_OUTSTANDING=$nro NUM_WRITE_OUTSTANDING=$nwo MAX_BURST_LENGTH=$mbl"
}

set s02_nro [get_property -quiet CONFIG.NUM_READ_OUTSTANDING [get_bd_intf_pins smartconnect_0/S02_AXI]]
set m00_nro [get_property -quiet CONFIG.NUM_READ_OUTSTANDING [get_bd_intf_pins smartconnect_0/M00_AXI]]
set m00_mbl [get_property -quiet CONFIG.MAX_BURST_LENGTH [get_bd_intf_pins smartconnect_0/M00_AXI]]
set npu_mbl [get_property -quiet CONFIG.MAX_BURST_LENGTH [get_bd_intf_pins NPU_0/M_AXI]]
if {$s02_nro ne "16" || $m00_nro ne "16"} {
    puts ">> \[TCL\] WARNING: smartconnect_0 NUM_READ_OUTSTANDING S02_AXI='$s02_nro', M00_AXI='$m00_nro' (expected 16)"
}
if {$npu_mbl ne "256" || $m00_mbl ne "256"} {
    puts ">> \[TCL\] WARNING: MAX_BURST_LENGTH NPU_0/M_AXI='$npu_mbl', M00_AXI='$m00_mbl' (expected 256)"
}

set uart_clk [get_property CONFIG.C_S_AXI_ACLK_FREQ_HZ [get_bd_cells axi_uartlite_0]]
set uart_baud [get_property CONFIG.C_BAUDRATE [get_bd_cells axi_uartlite_0]]
set uart_lo [expr {$cpu_freq_hz * 0.99}]
set uart_hi [expr {$cpu_freq_hz * 1.01}]
puts ">> \[TCL\] axi_uartlite_0 C_S_AXI_ACLK_FREQ_HZ = $uart_clk (baud = $uart_baud)"
if {$uart_clk < $uart_lo || $uart_clk > $uart_hi} {
    error ">> \[TCL\] axi_uartlite_0 C_S_AXI_ACLK_FREQ_HZ=$uart_clk is outside 1% of $cpu_freq_hz Hz"
}
