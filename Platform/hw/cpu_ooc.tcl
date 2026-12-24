# Out-of-context timing check of the CPU alone (no SoC, no block design):
# synthesize, place and route hw/srcs/sources_1/imports at 81.25 MHz (12.308 ns), then report.
#
#   vivado -mode batch -source Platform/hw/cpu_ooc.tcl [-tclargs OUT_DIR [synth]]

set script_dir [file dirname [file normalize [info script]]]
set root_dir   [file normalize "$script_dir/.."]
set hw_srcs    "$script_dir/srcs"
set out_dir    [file normalize "$root_dir/build/hw/cpu_ooc"]
set synth_only 0
if {$argc >= 1} { set out_dir [file normalize [lindex $argv 0]] }
if {$argc >= 2 && [lindex $argv 1] eq "synth"} { set synth_only 1 }
file mkdir $out_dir

set_part xc7a100tcsg324-1

set defs_file [file normalize "$hw_srcs/sources_1/riscv_defs.v"]
set boot_hex  [file normalize "$root_dir/build/boot/boot.hex"]

# Read Verilog/SV sources
read_verilog $defs_file
set_property file_type "Verilog Header" [get_files $defs_file]
set_property is_global_include true [get_files $defs_file]

set v_files  [glob -nocomplain "$hw_srcs/sources_1/imports/*.v"]
set sv_files [glob -nocomplain "$hw_srcs/sources_1/imports/*.sv"]
# Exclude SoC.v (and riscv_defs.v if ever present) from standalone CPU OOC build
set v_files_clean {}
foreach f $v_files {
    set norm [file normalize $f]
    if {$norm ne $defs_file && [file tail $norm] ne "SoC.v"} {
        lappend v_files_clean $f
    }
}

if {[llength $v_files_clean] > 0} { read_verilog $v_files_clean }
if {[llength $sv_files] > 0}      { read_verilog -sv $sv_files }
if {[file exists $boot_hex]} {
    read_mem $boot_hex
} else {
    puts ">> \[CPU OOC\] WARNING: boot.hex not found at $boot_hex"
}

synth_design -top CPU -mode out_of_context -flatten_hierarchy rebuilt

# 81.25 MHz = 12.308 ns (matches MIG ui_clk)
create_clock -name clk -period 12.308 [get_ports clk]

proc report_all {out_dir tag} {
    report_timing_summary -delay_type min_max -max_paths 20 -input_pins -file $out_dir/timing_$tag.rpt
    report_timing -sort_by slack -max_paths 20 -path_type full -input_pins -file $out_dir/worst_paths_$tag.rpt
    report_utilization -hierarchical -hierarchical_depth 3 -file $out_dir/util_$tag.rpt

    set paths [get_timing_paths -max_paths 20000 -nworst 1 -slack_lesser_than 0]
    array set count {}
    array set worst {}
    foreach p $paths {
        set ep [get_property ENDPOINT_PIN $p]
        set parts [split $ep /]
        set unit [join [lrange $parts 0 1] /]
        set s [get_property SLACK $p]
        if {![info exists count($unit)]} { set count($unit) 0; set worst($unit) 0 }
        incr count($unit)
        if {$s < $worst($unit)} { set worst($unit) $s }
    }
    set f [open $out_dir/failing_$tag.txt w]
    puts $f "failing endpoints (up to 20000) by unit: count, worst slack (ns)"
    foreach unit [lsort [array names count]] {
        puts $f [format "%-40s %6d %9.3f" $unit $count($unit) $worst($unit)]
    }
    close $f

    set wp [get_timing_paths -max_paths 1]
    puts ">> \[CPU OOC $tag\] WNS = [get_property SLACK $wp] ns"
    puts [exec cat $out_dir/failing_$tag.txt]
}

report_all $out_dir synth
if {$synth_only} { return }

opt_design
place_design
phys_opt_design
route_design
report_all $out_dir routed
write_checkpoint -force $out_dir/cpu_routed.dcp
