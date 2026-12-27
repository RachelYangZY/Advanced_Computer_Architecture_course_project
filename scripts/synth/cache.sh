#!/usr/bin/env bash
# Prepare a private cached CVW run. DC is never invoked without --run.
set -euo pipefail
umask 077
unset CDPATH
usage() {
    echo "Usage: bash $0 {base|x7|x9|x10} LOCAL_CVW COURSE_SETUP [0|1] [--run]"
    echo "Set SAED32 and optionally TMPDIR. MAXOPT defaults to 0."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 3 || $# > 5 )); then usage >&2; exit 2; fi
variant=$1
case "$variant" in
    base|x7|x10) rev=0e2a5754ebef7b5e79fff862f35611f9be91251e ;;
    x9)          rev=4d48ffad647a611dac15bbcaed49faef73c8bde2 ;;
    *) usage >&2; exit 2 ;;
esac
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$2" && pwd -P)
setup=$(realpath -- "$3")
shift 3
maxopt=0
if [[ ${1:-} == 0 || ${1:-} == 1 ]]; then maxopt=$1; shift; fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --run ]]; then usage >&2; exit 2; fi

fail() { echo "cache.sh: $*" >&2; exit 1; }
[[ -f $setup && -s $setup && -r $setup ]] || fail "need a readable course .synopsys_dc.setup"
export SAED32=${SAED32:?Set SAED32 to the installed SAED32 EDK}
SAED32=$(cd -- "$SAED32" && pwd -P)
for db in stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db sram/db_nldm/saed32sram_tt1p05v25c.db; do
    [[ -r "$SAED32/lib/$db" ]] || fail "missing SAED32/lib/$db"
done
if (( $# )); then command -v dc_shell-xg-t >/dev/null || fail "DC not on PATH"; fi

# Do not inherit a worktree/index or an outer make's targets and output paths.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR MAKEFLAGS MFLAGS MAKEFILES GNUMAKEFLAGS
export GIT_NO_REPLACE_OBJECTS=1
git -C "$repo" cat-file -e "$rev^{commit}" || fail "missing pinned CVW revision $rev"
parent=$(cd -- "${TMPDIR:-/tmp}" && pwd -P)
[[ $parent =~ ^[a-zA-Z0-9_./+-]+$ ]] || fail "use a simple TMPDIR path for the CVW Makefile"
[[ "$parent/" != "$repo/"* ]] || fail "choose a TMPDIR outside the source tree"
work=$(mktemp -d "$parent/cvw-$variant-opt$maxopt.XXXXXXXX")
export WALLY="$work/cvw"
echo "Workspace: $work (retained)"
# Borrow only Git objects; local edits, ignored files and branch state never enter the run.
git clone -q --shared --no-checkout -- "$repo" "$WALLY"
git -C "$WALLY" -c core.autocrlf=false checkout -q --detach "$rev"
[[ $(git -C "$WALLY" rev-parse HEAD) == "$rev" ]] || fail "unexpected checkout"
cd "$WALLY/synthDC"
mv .synopsys_dc.setup .synopsys_dc.setup.upstream
ln -s -- "$setup" .synopsys_dc.setup
cp "$here"/ram1p1rwbe_64x{128,44}.sv ../src/generic/mem/
cp "$here/check_cache.tcl" scripts/
python3 "$here/campaign.py" prepare "$variant"

config=rv64imc_syn_${variant}_cache
out=runs/${config}_opt${maxopt}
args=(-j1 synth "WALLY=$WALLY" DESIGN=wallypipelinedcore CONFIG="$config"
      MOD=orig TECH=saed32psyn FREQ=550 USESRAM=1 MAXOPT="$maxopt" AUTOUNGROUP=0
      SAIFPOWER=0 MAXCORES=1 DRIVE=FLOP LYNN=0 OUTPUTDIR="$out"
      CONFIGDIR="$out/config" OLDCONFIGDIR="$WALLY/config" SHELL=/bin/bash)
echo "$variant @ $rev  WALLY=$WALLY"
{
    echo "CVW $rev"
    printf '%q ' make "${args[@]}"
    printf '\n'
    make -n "${args[@]}"
} > "$work/plan.txt"
grep -q 'dc_shell-xg-t -64bit -topographical_mode' "$work/plan.txt" || fail "not topographical"
if (( $# == 0 )); then
    echo "Prepared only. See $work/plan.txt; repeat with --run for a new checked run."
    exit 0
fi
make "${args[@]}" 2>&1 | tee "$work/make.log"
python3 "$here/campaign.py" verify "$out"
echo "Verified: $WALLY/synthDC/$out/reports"
