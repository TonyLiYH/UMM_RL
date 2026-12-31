#!/usr/bin/env bash
set -eu
shasum -a 256 scripts/t868/*.sh src/comppareto/functional/*.py configs/condition/*.json scripts/model_storage_preflight.py > scripts/t868/bridge.sha256
