#!/usr/bin/env bash
# Fine-tune tiny-voca-arabic v2.1 on Saudi Arabic on a rented GPU (Vast.ai), end to end.
#
# Instance: one RTX 4090 (or similar, >= 16 GB VRAM), >= 32 GB RAM (training keeps all features in memory),
# >= 40 GB disk, a PyTorch image with CUDA (e.g. pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime).
# Environment variable (Vast "Env" field, never in this file): HF_TOKEN = a Hugging Face token with write access.
#
#   bash run.sh            # or: STEPS=30000 MAX_HOURS=3 AUTO_STOP=1 bash run.sh
#   SALMAN_FROM=pm2 RUN_REPO=hadeelbkh/tiny-voca-saudi-run-pm2 STEPS=15000 bash run.sh   # another run
#
# Steps: clone the code -> install -> download features and alignments (private dataset) -> tests ->
# adapt the v2.1 checkpoint -> train in 30-minute chunks, uploading the run to a private model repo after each
# chunk -> (with AUTO_STOP=1) stop the instance. Rerunning the script continues an interrupted run.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN in the instance environment}"

STEPS=${STEPS:-30000}            # total training steps
MAX_HOURS=${MAX_HOURS:-3}        # hard budget: training saves and stops before this
AUTO_STOP=${AUTO_STOP:-0}        # 1 = stop the instance when training ends; 0 = leave it running for testing
WORK=${WORK:-/workspace}
CODE_REPO=https://github.com/hadeelbkh/tiny-voca.git
BRANCH=saudi
DATA_REPO=hadeelbkh/tiny-voca-saudi-features      # private dataset
RUN_REPO=${RUN_REPO:-hadeelbkh/tiny-voca-saudi-run}   # private model repo for checkpoints and logs (one per run)
SARA_FROM=${SARA_FROM:-nf2}      # MSA voice each new voice starts from
SALMAN_FROM=${SALMAN_FROM:-nm2}
RUN="$WORK/run"

cd "$WORK"
[ -d tiny-voca ] || git clone --branch "$BRANCH" --depth 1 "$CODE_REPO" tiny-voca
cd tiny-voca
git log --oneline -1

# The image's torch matches the host driver: keep it, add only what training needs.
pip install -q --no-deps -e .
pip install -q "numpy>=1.24,<3" "soundfile>=0.12" "onnxruntime>=1.20" tqdm "huggingface-hub>=0.34,<2"
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "no GPU visible"
print("torch", torch.__version__, torch.cuda.get_device_name(0))
EOF
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -g | head -2

python - <<EOF
from huggingface_hub import snapshot_download, hf_hub_download
snapshot_download("$DATA_REPO", repo_type="dataset", local_dir="$WORK/data", max_workers=16)
hf_hub_download("oddadmix/tiny-voca-arabic-v2.1", "tiny-voca-arabic-v2.1.pt", local_dir="$WORK/v2.1")
EOF
du -sh "$WORK/data"

PYTHONPATH=src:tests python -m unittest tests/test_frontend.py tests/test_data.py tests/test_model.py

if [ ! -f "$WORK/saudi-init.pt" ]; then
  # Starting voices: by default the closest MSA voice by pitch and spectral envelope.
  PYTHONPATH=src python scripts/saudi/adapt_checkpoint.py --checkpoint "$WORK/v2.1/tiny-voca-arabic-v2.1.pt" \
      --config configs/saudi.json --output "$WORK/saudi-init.pt" --voice "sara=$SARA_FROM" --voice "salman=$SALMAN_FROM"
fi

# One deadline for the whole run, kept across reruns of this script.
[ -f "$WORK/deadline.json" ] || python -c "import json, time; print(json.dumps({'deadline': time.time() + $MAX_HOURS * 3600}))" > "$WORK/deadline.json"

python - <<EOF
from huggingface_hub import HfApi
HfApi().create_repo("$RUN_REPO", repo_type="model", private=True, exist_ok=True)
EOF

# A fresh instance continues an interrupted run from its last upload.
if [ ! -f "$RUN/last.pt" ]; then
  python - <<EOF
from huggingface_hub import HfApi, snapshot_download
if "last.pt" in HfApi().list_repo_files("$RUN_REPO"):
    snapshot_download("$RUN_REPO", local_dir="$RUN", allow_patterns=["*.json", "*.jsonl", "last.pt"])
    print("continuing the uploaded run")
EOF
fi

# Fine-tuning recipe. The model is already trained, so the from-scratch schedule is shortened: short warm-up,
# a short teacher-forcing phase, the adversarial phase (critics trained anew) from step 2000, a lower learning rate.
RECIPE=(--train "$WORK/data/annotations/r2/train.jsonl" --validation "$WORK/data/annotations/r2/validation.jsonl"
        --acoustic-root "$WORK/data/features" --config configs/saudi.json --output "$RUN" --steps "$STEPS"
        --learning-rate 2e-4 --warmup 500 --teacher-hold 1000 --teacher-ramp 3000 --gan-start 2000 --gan-ramp 2000
        --save-every 1000 --keep-every 5000 --deadline-file "$WORK/deadline.json" --max-seconds 1800)

step() { python -c "import json; print(json.loads(open('$RUN/metrics.jsonl').read().strip().split('\n')[-1]).get('step', 0))" 2>/dev/null || echo 0; }
upload() {
  python - <<EOF
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id="$RUN_REPO", folder_path="$RUN", commit_message="step $(step)",
                      allow_patterns=["*.json", "*.jsonl", "last.pt", "inference.pt", "step-*.pt"])
EOF
}

while true; do
  status=0
  if [ -f "$RUN/last.pt" ]; then
    PYTHONPATH=src python -m tiny_voca.train "${RECIPE[@]}" --resume "$RUN/last.pt" || status=$?
  else
    PYTHONPATH=src python -m tiny_voca.train "${RECIPE[@]}" --init-from "$WORK/saudi-init.pt" --new-data || status=$?
  fi
  echo "chunk ended at step $(step) (exit ${status:-0})"
  upload
  if [ "$(step)" -ge "$STEPS" ] || [ "${status:-0}" -ne 0 ] || python -c "import json, time, sys; sys.exit(time.time() < json.load(open('$WORK/deadline.json'))['deadline'] - 300)"; then
    break
  fi
done
echo "finished at step $(step); run uploaded to https://huggingface.co/$RUN_REPO"

# With AUTO_STOP=1, stop (not destroy) the instance so the GPU is no longer billed.
if [ "$AUTO_STOP" = 1 ] && [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ]; then
  pip install -q vastai && vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" || true
fi
