#!/usr/bin/env bash
# One-time SSH setup for the NTHU workstation (run in WSL).
# Creates a key and ~/.ssh/config entries "bigbird" and "ws24" (jump through bigbird).
# Afterwards run the two ssh-copy-id commands printed at the end (each asks for the password once).
set -e
mkdir -p ~/.ssh && chmod 700 ~/.ssh
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C "wsl-aca-project"
if ! grep -q "^Host ws24" ~/.ssh/config 2>/dev/null; then
cat >> ~/.ssh/config <<'EOF'
Host bigbird
    HostName bigbird.ee.nthu.edu.tw
    Port 11922
    User ee645519
    IdentityFile ~/.ssh/id_ed25519
    StrictHostKeyChecking accept-new
    ServerAliveInterval 60

Host ws24
    HostName ws24
    User ee645519
    ProxyJump bigbird
    IdentityFile ~/.ssh/id_ed25519
    StrictHostKeyChecking accept-new
    ServerAliveInterval 60
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h-%p
    ControlPersist 10m
EOF
fi
chmod 600 ~/.ssh/config
echo
echo "Now run these two commands (each asks for your workstation password once):"
echo "  ssh-copy-id bigbird"
echo "  ssh-copy-id ws24"
echo "Then test:  ssh ws24 hostname"
