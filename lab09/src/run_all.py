"""Run every Lab 9 measurement in order: python lab09/src/run_all.py
Before running, follow report/protocol.md (close apps, plug in the laptop)."""
import task2_latency, task3_batch_throughput, task4_threads, task5_roofline, \
    task6_energy_carbon, task7_pytorch_vs_onnx

for name, mod in [("Task 2", task2_latency), ("Task 3", task3_batch_throughput),
                  ("Task 4", task4_threads), ("Task 5", task5_roofline),
                  ("Task 6", task6_energy_carbon), ("Task 7", task7_pytorch_vs_onnx)]:
    print(f"\n===== {name} =====", flush=True)
    mod.main()
