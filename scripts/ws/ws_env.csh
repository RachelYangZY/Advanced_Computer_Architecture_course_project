# Tool environment for non-interactive ssh commands on ws24 (copy of ~/.tcshrc without the prompt guard).
# Installed to ~/ws_env.csh by `scripts/ws/ws.sh setup`.
setenv WALLY ~/cvw
set path = ($WALLY/bin $path)
setenv SAED32 /usr/cadtool/ee6455/SAED32_EDK
source /usr/cadtool/user_setup/08-synthesis.csh
source /usr/cadtool/user_setup/08-rtl_arch.csh
setenv SYNOPSYS_LC_ROOT /usr/cadtool/cad/synopsys/lc/2018.06
set path = ($SYNOPSYS_LC_ROOT/bin $path)
source /usr/cadtool/user_setup/08-vcs.csh
