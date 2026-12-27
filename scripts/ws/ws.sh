#!/usr/bin/env bash
# Drive the NTHU workstation (ws24) from WSL. Needs scripts/ws/setup_ssh.sh done once (key login, host "ws24").
# Remote shell is tcsh; ~/.tcshrc exits for non-interactive shells, so every command first sources
# ~/ws_env.csh (installed by `ws.sh setup` from scripts/ws/ws_env.csh).
#
#   ws.sh setup                                install ~/ws_env.csh and ~/runs on ws24
#   ws.sh sh '<command>'                       run a tcsh command in ~/cvw
#   ws.sh push <local files...>                copy to ~/cvw/examples/C/imc/ on ws24
#   ws.sh checkout <branch>                    git fetch + checkout in ~/cvw (ws24 never commits)
#   ws.sh compile <config> <wkdir-name> [--fast]
#                                              run_vcs compile into $WALLY/sim/vcs/wkdir/<wkdir-name> (foreground);
#                                              --fast: no debug info, +rad (whole-model runs)
#   ws.sh run <config> <wkdir-name> <prog> [tag]
#                                              background run_vcs run of examples/C/imc/<prog>;
#                                              program output (HTIF putchar) and simulator log -> ~/runs/<tag>.log
#   ws.sh speed <wkdir-name> <prog> <n>        foreground run stopped after n instructions (simulator speed:
#                                              simulated time / 10 = cycles, against the reported CPU time)
#   ws.sh status                               background runs and the tail of their logs
#   ws.sh progress                             per run: PROF lines printed so far, TOTAL and RESULT once done
#   ws.sh fetch <tag> [local dir]              copy ~/runs/<tag>.* back (default results/rtl/runs)
#   ws.sh synth <config> <MHz> [tag] [MAXOPT] [USESRAM]
#                                              background DC of wallypipelinedcore (defaults MAXOPT=1 USESRAM=0)
set -euo pipefail
H=ws24
here="$(cd "$(dirname "$0")" && pwd)"
E='source ~/ws_env.csh >& /dev/null;'
q() { ssh $H "$E $1" 2> >(grep -v xhost >&2); }
cmd=${1:?usage: ws.sh setup|sh|push|checkout|compile|run|status|fetch|synth ...}; shift
case "$cmd" in
  setup)    scp "$here/ws_env.csh" $H:ws_env.csh 2>&1 | grep -v xhost || true; q 'mkdir -p ~/runs; which vcs dc_shell-xg-t' ;;
  sh)       q "cd ~/cvw; $*" ;;
  push)     scp "$@" $H:cvw/examples/C/imc/ 2>&1 | grep -v xhost || true ;;
  checkout) q "cd ~/cvw; git fetch -q origin && git checkout -q $1 && git pull -q --ff-only origin $1; git log --oneline -1" ;;
  compile)  q "cd ~/cvw; python3 \$WALLY/sim/vcs/run_vcs compile $1 none --wkdir \$WALLY/sim/vcs/wkdir/$2 ${*:3} |& tail -3" ;;
  run)
    cfg=$1; wk=$2; prog=$3; tag=${4:-$3}
    # ssh -f: the remote session stays open for the whole run, so the local client goes to the background
    ssh -f -n $H "$E cd ~/cvw; date > ~/runs/$tag.start; rm -f ~/runs/$tag.end; \
      (nohup python3 \$WALLY/sim/vcs/run_vcs run $cfg $prog --wkdir \$WALLY/sim/vcs/wkdir/$wk \
       --args +ElfFile=\$WALLY/examples/C/imc/$prog > ~/runs/$tag.log < /dev/null; date > ~/runs/$tag.end) < /dev/null >& /dev/null &" \
      > /dev/null 2>&1
    echo "started $tag on $H" ;;
  speed)    q "cd \$WALLY/sim/vcs/wkdir/$1; ./sim_out +TEST=speed +ElfFile=\$WALLY/examples/C/imc/$2 +INSTR_LIMIT=$3 -no_save |& tail -3" ;;
  status)   q 'cd ~/runs; foreach f (*.log)
echo "== $f"; if ( -e $f:r.end ) echo "   started `cat $f:r.start` finished `cat $f:r.end`"; tail -n 2 $f
end' ;;
  progress) q 'cd ~/runs; foreach f (*.log)
echo "$f:r -- `grep -c ^PROF $f` ops done `grep -h ^TOTAL $f` `grep -h ^RESULT $f`"
end' ;;
  fetch)    d=${2:-results/rtl/runs}; mkdir -p "$d"; scp "$H:runs/$1.*" "$d/" 2>&1 | grep -v xhost || true ;;
  synth)
    cfg=$1; f=$2; tag=${3:-synth_${1}_$2}; maxopt=${4:-1}; usesram=${5:-0}
    ssh -f -n $H "$E cd ~/cvw/synthDC; date > ~/runs/$tag.start; rm -f ~/runs/$tag.end; (nohup make synth DESIGN=wallypipelinedcore CONFIG=$cfg \
      TECH=saed32psyn FREQ=$f USESRAM=$usesram MAXOPT=$maxopt AUTOUNGROUP=0 SAIFPOWER=0 > ~/runs/$tag.log < /dev/null; date > ~/runs/$tag.end) < /dev/null >& /dev/null &" \
      > /dev/null 2>&1
    echo "started $tag on $H (MAXOPT=$maxopt USESRAM=$usesram)" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
