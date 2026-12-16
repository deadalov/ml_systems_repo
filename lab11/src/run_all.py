"""Run every Lab 11 task in order: python src/run_all.py"""
import task1_corruptions, task2_fgsm, task3_fairness, task5_project_hardening, task6_bitflips

for name, mod in [("Task 1", task1_corruptions), ("Task 2", task2_fgsm),
                  ("Task 3", task3_fairness), ("Task 5", task5_project_hardening),
                  ("Task 6 (stretch)", task6_bitflips)]:
    print(f"\n===== {name} =====")
    mod.main()
