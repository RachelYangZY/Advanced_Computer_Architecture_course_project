#!/usr/bin/env bash
# Drive the NTHU workstation (ws24) from WSL. Needs scripts/ws/setup_ssh.sh done once (key login, host "ws24").
# Remote shell is tcsh; ~/.tcshrc exits for non-interactive shells, so every command first sources
# ~/ws_env.csh (installed by `ws.sh setup` from scripts/ws/ws_env.csh).
#
#   ws.sh setup                                install ~/ws_env.csh and ~/runs on ws24
#   ws.sh sh '<command>'                       run a tcsh command in ~/cvw
#   ws.sh push <local files...>                copy to ~/cvw/examples/C/imc/ on ws24
#   ws.sh checkout <branch>                    git fetch + checkout in ~/cvw (ws24 never commits)
#   ws.sh compile <config> <wkdir-name>        run_vcs compile into $WALLY/sim/vcs/wkdir/<wkdir-name> (foreground)
#   ws.sh run <config> <wkdir-name> <prog> [tag]
#                                              background run_vcs run of examples/C/imc/<prog>;
#                                              program output (HTIF putchar) and simulator log -> ~/runs/<tag>.log
#   ws.sh status                               background runs and the tail of their logs
#   ws.sh fetch <tag> [local dir]              copy ~/runs/<tag>.* back (default results/rtl/runs)
#   ws.sh synth <config> <MHz> [tag]           background DC synthesis of wallypipelinedcore (MAXOPT=1)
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
  compile)  q "cd ~/cvw; python3 \$WALLY/sim/vcs/run_vcs compile $1 none --wkdir \$WALLY/sim/vcs/wkdir/$2 |& tail -3" ;;
  run)
    cfg=$1; wk=$2; prog=$3; tag=${4:-$3}
    q "cd ~/cvw; date > ~/runs/$tag.start; rm -f ~/runs/$tag.end; \
      (nohup python3 \$WALLY/sim/vcs/run_vcs run $cfg $prog --wkdir \$WALLY/sim/vcs/wkdir/$wk \
       --args +ElfFile=\$WALLY/examples/C/imc/$prog > ~/runs/$tag.log < /dev/null; date > ~/runs/$tag.end) >& /dev/null &"
    echo "started $tag on $H" ;;
  status)   q 'cd ~/runs; foreach f (*.log)
echo "== $f"; if ( -e $f:r.end ) echo "   started `cat $f:r.start` finished `cat $f:r.end`"; tail -n 2 $f
end' ;;
  fetch)    d=${2:-results/rtl/runs}; mkdir -p "$d"; scp "$H:runs/$1.*" "$d/" 2>&1 | grep -v xhost || true ;;
  synth)
    cfg=$1; f=$2; tag=${3:-synth_${1}_$2}
    q "cd ~/cvw/synthDC; date > ~/runs/$tag.start; rm -f ~/runs/$tag.end; (nohup make synth DESIGN=wallypipelinedcore CONFIG=$cfg \
      TECH=saed32psyn FREQ=$f USESRAM=0 MAXOPT=1 AUTOUNGROUP=0 SAIFPOWER=0 > ~/runs/$tag.log < /dev/null; date > ~/runs/$tag.end) >& /dev/null &"
    echo "started $tag on $H" ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
