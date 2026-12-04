#!/bin/bash
# Fila das medições pedidas nas correções da banca (zero-shot no teste completo e sonda).
cd "$(dirname "$0")/.."
set -x
uv run --no-sync python scripts/10_zeroshot_completo.py --model qwen35-0.8b --amostra 2000 --batch 1
uv run --no-sync python scripts/10_zeroshot_completo.py --model qwen35-2b --amostra 2000 --batch 1
uv run --no-sync python scripts/10_zeroshot_completo.py --model gemma3-1b --amostra 2000 --batch 32
uv run --no-sync python scripts/10_zeroshot_completo.py --model gemma3-4b --amostra 2000 --batch 16
uv run --no-sync python scripts/11_sonda_especialidade_citada.py
echo FIM_FILA
