"""Run every Lab 6 experiment in order (~75 min on a 2-vCPU machine):
python lab06/src/run_all.py
Timing-sensitive studies (profile, num_workers, batch size) run first, one at a time."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ["train.py", "--config", str(HERE.parent / "configs" / "base.yaml"), "--set", "mlflow.log_checkpoint=true"],
    ["task2_profile.py"], ["task3_num_workers.py"], ["task4_batch_size.py"],
    ["task5_optim_sched.py"], ["task6_grad_accum.py"], ["task7_resume.py"], ["export_mlflow.py"],
]
for step in STEPS:
    print(f"\n===== {step[0]} =====", flush=True)
    subprocess.run([sys.executable, str(HERE / step[0]), *step[1:]], check=True, cwd=HERE.parents[1])
