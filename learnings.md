# OPPE 1 - Technical Learnings

## 1. Feast Syntactic Updates (v0.51.0)
- `entity_key_serialization_version` must be set to `3` in `feature_store.yaml` to avoid deprecation bounds.
- `Entity` objects in `features.py` must explicitly define `value_type=ValueType.STRING` to prevent backend validation errors during `feast apply`.

## 2. DVC & GitHub Repositories
- Feature generations (like `features.parquet` and unified CSVs) should be dropped into isolated, dedicated outputs folders (`processed_v0/`, `feature_repo/data/`) that are explicitly added to `.gitignore`. This ensures heavy binary blobs are exclusively handled by DVC and never bloated into the GitHub history.

## 3. Context Execution (Vertex Workbench)
- Operations affecting filesystem tracking and git history must natively execute under the `jupyter` user (`sudo su - jupyter`) to maintain synchronous mapping with the Workbench Web UI.

## 4. Resource Constraints & OOM
- Running Feast's `get_historical_features` for exhaustive point-in-time joins on 600,000+ rows crashes standard `e2-standard-2` (8GB RAM) workbench instances. Bypassing the Feast join entirely and directly parsing the tracked Parquet arrays is a necessary adaptation to execute the hyperparameter tuning within memory constraints.

## 5. MLflow 3.x Model Storage Behavior
- When using `registered_model_name=` inside `mlflow.sklearn.log_model()`, MLflow 3.x stores model artifacts under:
  ```
  mlruns/<experiment_id>/models/m-<uuid>/artifacts/
  ```
  instead of the older `mlruns/<experiment_id>/<run_id>/artifacts/model/`.
- The `run_id` directory contains metadata and non-model artifacts (like logs/reports), while the model weights are decoupled.

## 6. MLflow Absolute Path Problem in CI
- MLflow stores absolute filesystem paths in the backend (e.g., `/home/jupyter/...`). When a CI runner pulls `mlruns/` via DVC, the files exist at a different absolute path (e.g., `/home/runner/work/...`).
- **Fix**: Use `search_model_versions()` to get the model version info, extract the unique `model_id` (from the `source` field), and then use `glob.glob()` to search for that ID under `mlruns/*/models/` on the local disk. This makes model loading machine-independent.

## 7. CML Comment Permissions
- By default, `GITHUB_TOKEN` in GitHub Actions often has restricted write access. Posting a CML report as a comment requires explicit permissions:
  ```yaml
  permissions:
    contents: read
    pull-requests: write
    issues: write
  ```
- Additionally, "Read and write permissions" must be enabled in Repository Settings → Actions → General → Workflow permissions.

## 8. DVC Execution Logic
- `mlruns/` and `mlflow.db` must be DVC-tracked so the CI runner can evaluate the registered model without re-training.
- After training, one must run `dvc add mlruns mlflow.db` and `dvc push` followed by a git push of the `.dvc` pointers to ensure the remote storage reflects the latest model versions.
