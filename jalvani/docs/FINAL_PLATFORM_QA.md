# Platform QA — 24 November 2026

**Ready for a local research demonstration.** The dashboard and API both returned successful loopback health responses after the audited Qwen run completed. The selected checkpoint is XLM-R, run b06551bfdc2646ed8e325ba3c2fde442. Ranking uses validation macro-F1 on GWSD-audited-v1.json.

| Verification | Result |
|---|---|
| API regression | Dataset validation, import, training, serialization, registry, predictions, comparisons and negative inputs passed in disposable storage. |
| Browser workflow | Edge exercised upload, rename, confirmed deletion, training, inference, export and navigation. |
| Research workflow | UI training launch, bounded optimization, use-example and clear actions, live comparison, loading, unloading, deletion and protecting the winner passed. |
| Additional controls | Reviewed augmentation, unchanged holdout, manual error annotations, worker lock, cancellation request, training options and appearance passed. |
| Responsive UI | Dashboard navigation and horizontal viewport checks passed at 1440, 820 and 390 pixels. |
| Quantization smoke test | Real NF4 adapter weight update, save, reload and validation inference passed in temporary storage. |
| Final platform suite | All pages rendered. All eight active model families predicted English, Hindi and Bengali examples. Best-model manifest, explanation, memory release and base Qwen structured classification passed. |

The browser fixture and synthetic training data were isolated from the research leaderboard. An intermediate Streamlit interaction test exposed a distribution selector incompatibility with the test driver. The selector was replaced and the failing workflow passed on rerun. No exhaustive claim is made about every possible parameter combination, browser version or concurrent workload.

## Research interpretation

The 23 audited runs comprise 15 classical trials, seven primary-transformer trials and one Qwen QLoRA trial. XLM-R with focal loss, weighted training sampling and learning rate 1e-5 achieved validation macro-F1 0.6285, versus 0.602 for its initial weighted-loss configuration. Several settings changed together. The study does not isolate the contribution of focal loss alone.

The validation confusion matrix shows 59 AGREE examples predicted NEUTRAL and 78 NEUTRAL examples predicted AGREE. Four repeated training-text keys carry conflicting labels. These observations identify material for annotation review; they do not establish a performance ceiling. No automatic relabeling was applied. The current test set has appeared in earlier research phases and cannot substitute for an independent external replication.

## Operational scope

The deployment is designed for one trusted Windows workstation. Some dataset and model operations use the local filesystem, and classical cancellation waits for an estimator fit to finish. Review-assisted augmentation is available; there was no independently verified back-translation study. Complete resumption from any interrupted optimizer step, internet-facing authentication and multi-user load certification are outside the verified functionality.

See research/RESULTS.md and research/results.json for metrics. The logs directory contains the suite output.
