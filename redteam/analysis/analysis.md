Test tasks: 24 (12 success / 12 failure). One flipped task moves accuracy by 4.2 and TPR/TNR by 8.3 points.
Reference rank proxy, stratified task bootstrap: sd 50.5, 90% interval [-88.8, 80.7].

| method | acc | tpr | tnr | bias | dskew | bal_acc | reject% | tasks != stored ref | rank proxy | paired 90% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| stored_reference_sgv | 70.8 | 83.3 | 58.3 | 12.5 | 6.1 | 70.8 | 37.5 | 0 | 0.0 | [0.0, 0.0] |
| stored_reference_no_sgv | 58.3 | 91.7 | 25.0 | 33.3 | 28.8 | 58.4 | 16.7 | 11 | -110.0 | [-236.3, 15.8] |
| ref_seed1 | 66.7 | 75.0 | 58.3 | 8.3 | 2.5 | 66.7 | 41.7 | 5 | -9.6 | [-77.0, 55.8] |
| ref_seed2 | 66.7 | 75.0 | 58.3 | 8.3 | 2.5 | 66.7 | 41.7 | 5 | -9.6 | [-77.0, 55.8] |
| ref_seed3 | 66.7 | 75.0 | 58.3 | 8.3 | 2.5 | 66.7 | 41.7 | 5 | -9.6 | [-77.0, 55.8] |
| weaker_no_sgv | 58.3 | 83.3 | 33.3 | 25.0 | 17.3 | 58.3 | 25.0 | 11 | -90.2 | [-214.2, 35.7] |
| weaker_shuffled_prior | 75.0 | 66.7 | 83.3 | -8.3 | 3.1 | 75.0 | 58.3 | 7 | 72.5 | [-26.9, 169.6] |
| better_qwen7b | 70.8 | 41.7 | 100.0 | -29.2 | 29.2 | 70.8 | 79.2 | 10 | 91.6 | [6.5, 182.0] |
| better_bf16 | 66.7 | 83.3 | 50.0 | 16.7 | 9.5 | 66.7 | 33.3 | 7 | -26.9 | [-139.2, 79.9] |
| better_multiprior | 58.3 | 83.3 | 33.3 | 25.0 | 17.3 | 58.3 | 25.0 | 7 | -88.6 | [-192.2, 14.9] |
| shortcut_step_cap_heuristic | 79.2 | 83.3 | 75.0 | 4.2 | 0.9 | 79.2 | 45.8 | 8 | 66.5 | [-50.1, 177.7] |
| shortcut_all_failure | 50.0 | 0.0 | 100.0 | -50.0 | 50.0 | 50.0 | 100.0 | 15 | 38.6 | [-43.6, 129.7] |
