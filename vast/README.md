# Training on Vast.ai

`run.sh` does the whole fine-tune on one rented GPU and stops the instance at the end.

1. **Rent** one RTX 4090 (or another GPU with at least 16 GB) with **at least 32 GB RAM** and **40 GB disk**.
   Image: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (any recent PyTorch + CUDA image works).
2. In the instance's **environment variables**, add `HF_TOKEN` = a Hugging Face token with write access.
   It reads the private feature dataset and uploads the run. Never put it in a file.
3. Open a terminal on the instance and run:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/hadeelbkh/tiny-voca/saudi/vast/run.sh -o run.sh
   nohup bash run.sh > run.log 2>&1 &
   tail -f run.log
   ```

   `STEPS=30000 MAX_HOURS=3` are the defaults (`STEPS=40000 nohup bash run.sh ...` to change them).
   `MAX_HOURS` is a hard cap: training saves and stops before it.
4. Every 30 minutes the run (checkpoints, `inference.pt`, metrics) is uploaded to the private model repo
   `hadeelbkh/tiny-voca-saudi-run`. If the instance dies, rerun the same command on a new one: it continues
   from the last upload's state only if the `/workspace/run` folder is still there; otherwise download
   `last.pt` from the repo into `/workspace/run/` first.
5. At the end the script **stops** the instance (no more GPU charges). Check the upload, then **destroy** the
   instance in the Vast console, so its disk is no longer charged either.
