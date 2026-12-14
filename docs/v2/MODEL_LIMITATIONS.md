# Model Limitations

1. **No real customer data.** Both tracks are synthetic.
   - The Kaggle training file is rule-labelled. In-distribution scores near 1.0 reflect the generator's rules, not predictive skill on real churn.
   - The simulated track is a known linear-plus-clip process with independent features.
2. **Snapshot data, not longitudinal.** There is no prediction time, observation window or outcome window. The task is *churn classification on a snapshot*, not future churn prediction. Temporal validation exists only as a simulation (simulated days with injected drift).
3. **External shift.** On the Kaggle testing file, which follows different labelling rules, the model's ranking and calibration degrade (see `MODEL_EVALUATION_REPORT.md`). A model developed on one data-generating process should not be expected to transfer without recalibration or retraining.
4. **Cost assumptions are illustrative.** The operating threshold minimises expected cost under FN = 5 × FP. Real costs (incentive, margin, contact capacity) must replace these before use.
5. **Fairness diagnostics are descriptive.** Group metrics with CIs are reported for gender, age, contract, subscription, tenure and spend. They are not a legal or regulatory fairness assessment, and the attribute set is limited to what the data contains.
6. **Explanations are associational.** SHAP, permutation importance and PDP describe model behaviour, not causal effects. On the Kaggle track they reproduce the label-generating rules.
7. **Concept drift cannot be detected without labels.** In production only data drift and prediction drift are observable. Performance monitoring requires delayed ground truth.
8. **Infrastructure not executed in this environment.** Docker, Kafka, Airflow, Trino, Feast/Redis and the MLflow server were not run, because the Docker daemon was unavailable. MLflow was exercised with a local file store. SQL ran on DuckDB, not Trino.
9. **HPO budgets are small and wall-clock bounded.** On a different machine, Optuna may complete a different number of trials.
10. **Not for credit decisions.** Nothing in this project is a credit-scoring model or a probability of default.
