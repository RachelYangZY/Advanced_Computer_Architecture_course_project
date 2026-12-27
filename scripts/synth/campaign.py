"""Internal helpers for cache.sh, run from the disposable synthDC directory."""

import os
from pathlib import Path
import re
import sys


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("unexpected CVW source; expected one " + repr(old))
    return text.replace(old, new)


def header(text, variant):
    # There is no tracked syn_base. Start with syn_x7 and turn off the
    # extensions. Never splice parameters from the other branch into cvw_t.
    flags = dict(ICACHE_SUPPORTED=1, DCACHE_SUPPORTED=1, USE_SRAM=1)
    for name in ("XQMAC8_SUPPORTED", "LDPI_SUPPORTED", "XACC_SUPPORTED"):
        flags[name] = int(variant != "base")
    if variant == "x9":
        flags.update(DSTREAM_SUPPORTED=1, DSTREAM_STREAMS=8)
    else:
        flags["DUAL_ISSUE_SUPPORTED"] = int(variant == "x10")
    for name, value in flags.items():
        pattern = rf"(?m)^(localparam\s+(?:logic|int)\s+{name}\s*=\s*)\d+;"
        text, count = re.subn(pattern, rf"\g<1>{value};", text)
        if count != 1:
            raise ValueError(f"expected one declaration of {name}, found {count}")
    if variant == "base":
        # Harmless extra zero in the ws24 base header; not a field of 0e2a575's P.
        anchor = "localparam logic XQMAC8_SUPPORTED"
        text = replace_once(text, anchor, "localparam logic DSTREAM_SUPPORTED = 0;\n" + anchor)
    return text


def makefile(text):
    text = replace_once(text, "ifeq ($(TECH), tsmc28psyn)",
                        "ifneq ($(filter tsmc28psyn saed32psyn saed32,$(TECH)),)")
    # The stock recipe silently ignores failed config copies, and its tee
    # masks DC failures. cache.sh sets SHELL=/bin/bash for pipefail.
    text = replace_once(text,
                        "\tcp -rf $(OLDCONFIGDIR)/$(CONFIG)/config.vh $(CONFIGDIR) | true\n"
                        "\tcp -rf $(OLDCONFIGDIR)/deriv/$(CONFIG)/config.vh $(CONFIGDIR) | true",
                        "\tcp $(OLDCONFIGDIR)/$(CONFIG)/config.vh $(CONFIGDIR)")
    return replace_once(text, "\tdc_shell-xg-t -64bit -topographical_mode",
                        "\tset -o pipefail; dc_shell-xg-t -64bit -topographical_mode")


def synth_tcl(text):
    # Topographical DC rejects wire-load mode (OPT-1406). With MAXOPT=1
    # there is no longer a core below the wrapper to switch to (UID-109).
    text = replace_once(text, 'if {$tech != "tsmc28psyn"} {',
                        'if {![shell_is_in_topographical_mode]} {')
    text = replace_once(text, "if { $wrapper == 1 } {\n    set designname",
                        "if { $wrapper == 1 && $maxopt == 0 } {\n    set designname")
    text = replace_once(text, "\nlink\n", """
if {[catch {
    source scripts/check_cache.tcl
    if {![link]} {error "link failed"}
    check_cache linked
} reason]} {
    echo "CACHE_CHECK FAILED: $reason"
    exit 1
}
""")
    anchor = "# Eliminate need for assign statements (yuck!)"
    return replace_once(text, anchor, """if {[catch {check_cache mapped} reason]} {
    echo "CACHE_CHECK FAILED: $reason"
    exit 1
}
""" + anchor)


def prepare(variant):
    if Path.cwd() != Path(os.environ["WALLY"]) / "synthDC" or not Path(
            ".synopsys_dc.setup.upstream").is_file():
        raise ValueError("use cache.sh to create a private checkout")
    config = Path("../config")
    template = "x7" if variant == "base" else variant
    source = config / f"rv64imc_syn_{template}/config.vh"
    target = config / f"rv64imc_syn_{variant}_cache"
    generated = header(source.read_text(), variant)
    target.mkdir()
    (target / "config.vh").write_text(generated)
    for path, patch in [(Path("Makefile"), makefile), (Path("scripts/synth.tcl"), synth_tcl)]:
        path.write_text(patch(path.read_text()))


def check_log(log):
    bad = re.search(r"(?im)^\s*(?:Error:|Fatal:|CACHE_CHECK FAILED|Warning:.*"
                    r"(?:unable to resolve|unresolved reference|LINK-5\b)).*$", log)
    if bad:
        raise ValueError(bad.group().strip())
    for stage in ("linked", "mapped"):
        if f"CACHE_CHECK PASS {stage}" not in log.splitlines():
            raise ValueError(f"missing DC {stage} checks")


def check_area(area):
    if not re.search(r"(?m)^Number of macros/black boxes:\s+528\s*$", area):
        raise ValueError("expected exactly 528 macros and no other black boxes")
    for library in ("saed32rvt_tt1p05v25c", "saed32sram_tt1p05v25c"):
        if library not in area:
            raise ValueError(f"missing area library {library}")
    macro = re.search(r"(?m)^Macro/Black Box area:\s+([0-9.]+)\s*$", area)
    if not macro or abs(float(macro[1]) - 2410521.539062) > 1.0:
        raise ValueError("macro area inconsistent with ws24 TT SRAM library")


def verify(out):
    reports = out / "reports"
    check_log(Path("../../make.log").read_text(errors="replace"))
    check_area((reports / "area.rep").read_text())
    if not re.search(r"(?m)^fmax [0-9.]+ MHz", (reports / "fmax.rep").read_text()):
        raise ValueError("missing Fmax")
    for path in [reports / "qor.rep", out / "mapped/wallypipelinedcore.sv"]:
        if not path.stat().st_size:
            raise ValueError(f"empty {path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("use cache.sh")
    try:
        if sys.argv[1] == "prepare" and sys.argv[2] in ("base", "x7", "x9", "x10"):
            prepare(sys.argv[2])
        elif sys.argv[1] == "verify":
            verify(Path(sys.argv[2]))
        else:
            sys.exit("use cache.sh")
    except (ValueError, OSError) as exc:
        sys.exit(f"campaign: {exc}")
