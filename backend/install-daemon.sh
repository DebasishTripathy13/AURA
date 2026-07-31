#!/usr/bin/env bash
# Install Aura backend as a persistent systemd user service.
# Runs automatically on login — no need to keep Electron open.
# Usage: bash install-daemon.sh [--uninstall]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_NAME="aura"
SERVICE_FILE="$HOME/.config/systemd/user/${SERVICE_NAME}.service"

if [[ "$1" == "--uninstall" ]]; then
    echo "Stopping and removing Aura daemon..."
    systemctl --user stop "$SERVICE_NAME" 2>/dev/null || true
    systemctl --user disable "$SERVICE_NAME" 2>/dev/null || true
    rm -f "$SERVICE_FILE"
    systemctl --user daemon-reload
    echo "✓ Aura daemon removed"
    exit 0
fi

# Create user systemd dir
mkdir -p "$HOME/.config/systemd/user"

# Expand %h and %i in the template
sed \
    -e "s|%h|$HOME|g" \
    -e "s|%i|$(whoami)|g" \
    "$SCRIPT_DIR/aura.service" > "$SERVICE_FILE"

# Enable and start
systemctl --user daemon-reload
systemctl --user enable "$SERVICE_NAME"
systemctl --user start "$SERVICE_NAME"

echo ""
echo "✅ Aura daemon installed and started!"
echo ""
echo "Commands:"
echo "  systemctl --user status aura    # check status"
echo "  systemctl --user logs aura -f   # stream logs"
echo "  systemctl --user stop aura      # stop"
echo "  systemctl --user restart aura   # restart"
echo "  bash install-daemon.sh --uninstall  # remove"
echo ""
echo "The backend will now start automatically on login."
echo "The Electron companion window can connect to it at any time."
