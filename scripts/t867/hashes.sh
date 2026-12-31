#!/usr/bin/env bash
set -eu
shasum -a 256 scripts/t867/*.sh src/comppareto/functional/*.py configs/condition/*.json scripts/model_storage_preflight.py > scripts/t867/bridge.sha256
