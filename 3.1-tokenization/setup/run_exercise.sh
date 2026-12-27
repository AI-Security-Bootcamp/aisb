#!/bin/bash
# Quick runner for Day 3 bootcamp exercises on RunPod
# Usage: ./run_exercise.sh <command>
#
# Examples:
#   ./run_exercise.sh setup       # Install deps + download models (run first!)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="/workspace/model-cache"
export TRANSFORMERS_CACHE="/workspace/model-cache"

case "${1:-help}" in
    setup)
        echo "=== Day 3: Installing dependencies and downloading models ==="
        bash "$SCRIPT_DIR/setup_pod.sh"
        ;;
    help|*)
        echo "Day 3: LLM Inference Security — Exercise Runner"
        echo ""
        echo "Usage: ./run_exercise.sh <command>"
        echo ""
        echo "Commands:"
        echo "  setup    Install dependencies + download models (run first!)"
        ;;
esac
