# Cached DC run (December 25 settings)

On a Linux host with the course tool environment loaded, supply a **local** CVW
repository containing the pinned commit, the course `.synopsys_dc.setup` path,
and `SAED32` pointing to the installed EDK. Use Bash, Git, GNU make/coreutils,
grep and Python 3.6+. Actual runs also need licensed `dc_shell-xg-t`, SAED32 TT
RVT/SRAM `.db` files, Milkyway references and TLU+ configured by the setup.
Do not use the unmodified upstream setup.

```bash
# From the course project root; change paths for your installation.
export SAED32=/path/to/SAED32_EDK
repo=/path/to/cvw
setup=/path/to/course/.synopsys_dc.setup
bash scripts/synth/cache.sh x9 "$repo" "$setup" 0          # prepare + make -n
bash scripts/synth/cache.sh x7 "$repo" "$setup" 1 --run    # explicitly launch DC
```

Use `base`, `x7`, `x10` (0e2a575) or `x9` (4d48ffa with eight DSTREAM
streams, no X10 overlay). The December cached comparisons use MAXOPT 0
(default), plus 1 for X7. Each invocation makes a new private directory in
`${TMPDIR:-/tmp}`; choose writable, spacious scratch outside the repo without
spaces. `WALLY` points to the detached clone. It borrows the local Git object
store and symlinks the setup, so keep both available. No fetch or auto-cleanup.

`plan.txt` records the revision and make command. With `--run`, check
`make.log` and `cvw/synthDC/runs/rv64imc_syn_<variant>_cache_opt<0|1>/reports/`.
DC links SRAM cells directly from the library, without empty HDL models.
Checks require 260 byte and four word SRAMs **per cache** before flattening,
520 + 8 after compilation, and the archived TT macro area within 1 µm².
Elaboration checks cover XQMAC8, XREQUANT, XACC, dual issue and DSTREAM;
LDPI is an inline decode flag, not a separate cell. The checks validate
mapping, not timing closure, simulation correctness or identical QoR.

Offline checks (from the course project root, using its archived reports):

```bash
bash -n scripts/synth/cache.sh
python3 -B scripts/synth/test_campaign.py
```
