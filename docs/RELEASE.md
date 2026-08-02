# Release procedure

1. Freeze the dataset manifest and licenses.
2. Run the base-model benchmark on the locked evaluation set.
3. Run a five-step smoke test; inspect supervised token labels and sample generations.
4. Train the pilot candidate and compare it with the untouched base model.
5. Train the selected configuration with resumable checkpoints.
6. Publish the adapter to a private Hugging Face staging repository.
7. Reload the adapter in a clean runtime and rerun the evaluation suite.
8. Merge to 16-bit only after adapter acceptance; publish merged weights privately.
9. Review the generated model card, dataset disclosure, license, and limitations.
10. Make repositories public only with the exact `PUBLIC_RELEASE` confirmation in the notebook.
11. Create the Git tag `v1.0.0` and archive evaluation artifacts and hashes.

Public release is blocked when the training dataset contains `sample_only=true` records.

