# Training on Vast.ai

`run.sh` does the whole fine-tune on one rented GPU. The instance keeps running after training (and keeps
billing) so you can test on it; pass `AUTO_STOP=1` to have it stopped automatically instead.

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
   `hadeelbkh/tiny-voca-saudi-run`. If the instance dies, run the same command on a new one: it downloads
   the last upload and continues from there.
5. When training ends the log says `finished at step ...`. The instance is still running and billed: test on it,
   then **destroy** it in the Vast console. With `AUTO_STOP=1 nohup bash run.sh ...` the script stops it
   itself (useful for overnight runs); a stopped instance still bills its disk until destroyed.

## Another run

Each run needs its own `RUN_REPO`, or it resumes the previous one. For example, Salman starting from the
MSA voice pm2 instead of nm2, 15,000 steps:

```bash
SALMAN_FROM=pm2 RUN_REPO=hadeelbkh/tiny-voca-saudi-run-pm2 STEPS=15000 nohup bash run.sh > run.log 2>&1 &
```
