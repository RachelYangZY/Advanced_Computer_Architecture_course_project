# Called in the wrapper immediately after link (before any ungroup), and after
# compile. Count occurrences in the live design, not RTL definitions or text.
proc expect_cells {filter expected} {
    set cells [get_cells -quiet -hierarchical -filter $filter *]
    set actual [sizeof_collection $cells]
    if {$actual != $expected} {
        error "expected $expected cells matching '$filter', found $actual"
    }
    echo "CACHE_CHECK $filter : $actual"
}

proc check_cache {stage} {
    if {![shell_is_in_topographical_mode]} { error "not topographical" }
    # No HDL declarations for these cells. They must resolve to library leaves.
    foreach {ref count} {SRAM1RW64x8 520 SRAM1RW64x32 8} {
        set libcell [get_lib_cells -quiet saed32sram_tt1p05v25c/$ref]
        if {[sizeof_collection $libcell] != 1 || [get_attribute $libcell area] <= 0} {
            error "missing or zero-area SAED32 library cell $ref"
        }
        set filter "ref_name == $ref && is_hierarchical == false"
        expect_cells $filter $count
        if {$stage == "linked"} {
            foreach unit {ifu lsu} {
                expect_cells "$filter && full_name =~ */$unit/*" [expr {$count / 2}]
            }
        }
    }
    if {$stage == "linked"} {
        set cfg $::env(CONFIG)
        set ext [expr {$cfg != "rv64imc_syn_base_cache"}]
        expect_cells {ref_name =~ xqmac8*} $ext
        expect_cells {ref_name =~ xrequant*} $ext
        expect_cells {ref_name =~ xacc*} $ext
        expect_cells {ref_name =~ dualissue*} [expr {$cfg == "rv64imc_syn_x10_cache"}]
        expect_cells {ref_name =~ dstream*} [expr {$cfg == "rv64imc_syn_x9_cache"}]
    }
    echo "CACHE_CHECK PASS $stage"
}
