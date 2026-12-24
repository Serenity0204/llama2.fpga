# Out-of-context timing check of the single-clock NPU alone (no SoC, no BD):
# synthesize, place and route hw/srcs/NPU.v at 81.25 MHz (12.308 ns).
#
#   vivado -mode batch -source Platform/hw/npu_ooc.tcl [-tclargs OUT_DIR [synth]]

set script_dir [file dirname [file normalize [info script]]]
set out_dir [file normalize "$script_dir/../build/hw/npu_ooc"]
set synth_only 0
if {$argc >= 1} { set out_dir [file normalize [lindex $argv 0]] }
if {$argc >= 2 && [lindex $argv 1] eq "synth"} { set synth_only 1 }
file mkdir $out_dir

set_part xc7a100tcsg324-1
read_verilog [glob -nocomplain $script_dir/srcs/NPU.v $script_dir/srcs/npu/*/*.v $script_dir/srcs/npu/*/*/*.v]
synth_design -top NPU -mode out_of_context -flatten_hierarchy rebuilt

# Single clock domain: MIG ui_clk = 81.25 MHz (period 12.308 ns)
create_clock -name clk -period 12.308 [get_ports clk]

proc report_all {out_dir tag} {
    report_timing_summary -max_paths 20 -file $out_dir/timing_$tag.rpt
    report_utilization -hierarchical -hierarchical_depth 2 -file $out_dir/util_$tag.rpt
    set paths [get_timing_paths -max_paths 20000 -nworst 1 -slack_lesser_than 0]
    array set count {}
    array set worst {}
    foreach p $paths {
        set cell [get_cells -of_objects [get_property ENDPOINT_PIN $p]]
        set unit [lindex [split $cell /] 0]
        set s [get_property SLACK $p]
        if {![info exists count($unit)]} { set count($unit) 0; set worst($unit) 0 }
        incr count($unit)
        if {$s < $worst($unit)} { set worst($unit) $s }
    }
    set f [open $out_dir/failing_$tag.txt w]
    puts $f "failing endpoints (up to 20000) by unit: count, worst slack (ns)"
    foreach unit [lsort [array names count]] {
        puts $f [format "%-12s %6d %9.3f" $unit $count($unit) $worst($unit)]
    }
    close $f
    puts ">> \[OOC $tag\] WNS [get_property SLACK [get_timing_paths -max_paths 1]] ns"
    puts [exec cat $out_dir/failing_$tag.txt]
}

report_all $out_dir synth
if {$synth_only} { return }

opt_design
place_design
phys_opt_design
route_design
report_all $out_dir routed
write_checkpoint -force $out_dir/npu_routed.dcp
