#!/usr/bin/env bash
set -eu
shasum -a 256 scripts/t871/*.sh scripts/t871/materials.py src/comppareto/functional/*.py configs/condition/*.json scripts/model_storage_preflight.py > scripts/t871/bridge.sha256
