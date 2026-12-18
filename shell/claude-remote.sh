#!/bin/bash
# Run Claude Code in Docker for this repo and control it from the Claude app.
#
#   shell/claude-remote.sh build   # build the images strain and strain-claude
#   shell/claude-remote.sh setup   # once: log in, answer the prompts, then Ctrl-C
#   shell/claude-remote.sh start   # start the server in the background
#   shell/claude-remote.sh logs    # follow the server output
#   shell/claude-remote.sh shell   # bash in the running container
#   shell/claude-remote.sh stop    # stop and remove the container
#
# Environment overrides:
#   GPU              allow only this GPU (default: all; each command uses the emptiest one)
#   MEM_FRACTION     largest share of GPU memory per process (default: 0.25)
#   PERMISSION_MODE  default, acceptEdits, plan, ... (default: default)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=strain-claude
SERVER=(claude remote-control --name strain-off-grid --spawn same-dir
    --permission-mode "${PERMISSION_MODE:-default}")

set_run_args() {
    # Claude Code keeps the memory of a project under its path with / replaced by -
    local memory="$HOME/.claude/projects/${REPO//[^a-zA-Z0-9]/-}/memory"
    local author email
    author="$(git -C "$REPO" config user.name || true)"
    email="$(git -C "$REPO" config user.email || true)"

    run_args=(
        --init --gpus "${GPU:+device=}${GPU:-all}" --shm-size=8g
        -e "XLA_PYTHON_CLIENT_MEM_FRACTION=${MEM_FRACTION:-0.25}"
        -v "$REPO:/workdir" -w /workdir
        -v strain-claude-config:/root/.claude
    )
    [ -z "$author" ] || run_args+=(-e "GIT_AUTHOR_NAME=$author" -e "GIT_COMMITTER_NAME=$author")
    [ -z "$email" ] || run_args+=(-e "GIT_AUTHOR_EMAIL=$email" -e "GIT_COMMITTER_EMAIL=$email")
    [ ! -d "$HOME/data" ] || run_args+=(-v "$HOME/data:/mnt/nvme/data")
    [ ! -d "$memory" ] || run_args+=(-v "$memory:/root/.claude/projects/-workdir/memory")
    [ ! -f "$HOME/.claude/CLAUDE.md" ] || run_args+=(-v "$HOME/.claude/CLAUDE.md:/root/.claude/CLAUDE.md:ro")
}

case "${1:-}" in
    build)
        docker build -t strain "$REPO"
        docker build -t strain-claude "$REPO/docker/claude"
        ;;
    setup)
        set_run_args
        docker run --rm -it "${run_args[@]}" strain-claude \
            bash -c 'claude auth login && exec "$@"' setup "${SERVER[@]}"
        ;;
    start)
        set_run_args
        docker run -dit --name "$NAME" --restart unless-stopped "${run_args[@]}" strain-claude "${SERVER[@]}"
        echo "Started $NAME with GPU access: ${GPU:-all}. Check it with: $0 logs"
        ;;
    logs)  docker logs -f "$NAME" ;;
    shell) docker exec -it "$NAME" bash ;;
    stop)  docker rm -f "$NAME" ;;
    *)     sed -n '2,14p' "$0"; exit 1 ;;
esac
