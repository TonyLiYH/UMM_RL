#!/usr/bin/env bash
set -eu
shasum -a 256 scripts/t870/*.sh src/comppareto/functional/*.py configs/condition/*.json scripts/model_storage_preflight.py > scripts/t870/bridge.sha256
