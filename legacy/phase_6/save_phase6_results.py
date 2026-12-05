import json

results = [
    {
        "codabench_id": 1030139,
        "archive_file": "submission_exp1_baseline_top4_ft.zip",
        "timestamp_utc": "2026-11-03 17:51",
        "paradigm": "Exp 1: Baseline Top-4 Layers FT",
        "status": "Finished",
        "codabench_score": 0.8074,
        "local_dev_score": 0.808583,
        "generalization_delta": -0.001183,
        "role": "ACTIVE LEADERBOARD SUBMISSION (Selected)"
    },
    {
        "codabench_id": 1030590,
        "archive_file": "submission_exp2_compulsory_lorma.zip",
        "timestamp_utc": "2026-11-03 20:49",
        "paradigm": "Exp 2: Compulsory LoRMA (r=16, alpha=32)",
        "status": "Finished",
        "codabench_score": 0.8012,
        "local_dev_score": 0.803953,
        "generalization_delta": -0.002753,
        "role": "Verified (Multiplicative LoRMA Teacher)"
    },
    {
        "codabench_id": 1030624,
        "archive_file": "submission_exp3_comparative_lora.zip",
        "timestamp_utc": "2026-11-03 21:02",
        "paradigm": "Exp 3: Comparative Additive LoRA (r=16, alpha=32)",
        "status": "Finished",
        "codabench_score": 0.8018,
        "local_dev_score": 0.803742,
        "generalization_delta": -0.001942,
        "role": "Verified (Additive LoRA Adapter)"
    },
    {
        "codabench_id": 1030645,
        "archive_file": "submission_exp4_knowledge_distillat.zip",
        "timestamp_utc": "2026-11-03 21:09",
        "paradigm": "Exp 4: Knowledge Distillation (4-Layer Student)",
        "status": "Finished",
        "codabench_score": 0.7502,
        "local_dev_score": 0.751444,
        "generalization_delta": -0.001244,
        "role": "Verified (Compact 4-Layer Student, 78.2% Compression)"
    },
    {
        "codabench_id": 1030887,
        "archive_file": "submission_exp5_hierarchical_chunke.zip",
        "timestamp_utc": "2026-11-03 22:43",
        "paradigm": "Exp 5: Hierarchical Section-Aware Summarizer",
        "status": "Finished",
        "codabench_score": 0.7713,
        "local_dev_score": 0.772164,
        "generalization_delta": -0.000864,
        "role": "Verified (4 Rhetorical Chunks, 2048 Context)"
    },
    {
        "codabench_id": 1030893,
        "archive_file": "submission_exp6_rslora.zip",
        "timestamp_utc": "2026-11-03 22:46",
        "paradigm": "Exp 6: Rank-Stabilized LoRA (rsLoRA, r=32)",
        "status": "Finished",
        "codabench_score": 0.8017,
        "local_dev_score": 0.804478,
        "generalization_delta": -0.002778,
        "role": "Verified (rsLoRA Adapter, r=32, gamma=2.83)"
    }
]

with open("cs781_phase6_output/phase6_experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("Saved cs781_phase6_output/phase6_experiment_results.json")
