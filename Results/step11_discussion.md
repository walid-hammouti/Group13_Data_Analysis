# Step 11 discussion (summary)

Full discussion is in section 3 of `notebooks/16_comparison.ipynb`. Key points:

- Ranking (C1 macro F1): decision tree / random forest / HistGradientBoosting ~0.99 on stratified and temporal; MLP ~0.88-0.93; logistic/SVM ~0.76-0.84; KNN ~0.49-0.51; GaussianNB ~0.45; dummy 0.12.
- Trees win by re-learning the threshold-defined classes - a dataset property, not proof of field performance.
- Temporal < stratified for most models (SVM drops most): random-row CV is slightly optimistic for future periods.
- Spatial validation was not evaluated: sensor/zone/coordinate groups are not valid places (Steps 2/8/11-spatial).
- Ablations: C2 no effect (no missing values), C3 hurts SVM/KNN, C4 no clipping ~no change, C5 helps only logistic - keep C1.
- Assigned models (notebook 17): Extra Trees 0.895/0.861, MLP variants no gain (0.926 / 0.914 stratified), Stacking 0.997/0.994 - best overall at higher cost.
- Assigned-model preprocessing (notebook 19): ExtraTrees C4 ~same, MLP C2 identical / C3 slightly worse, Stacking C4 ~same as C1 - keep C1 defaults.
- C5 caveat: temporal features computed before stratified splitting (~1,891 train rows/fold have lag source in validation; temporal folds 0) - treat temporal as stronger evidence; scores assume same-timestamp measurements available at prediction time.
- Test set remains locked and untouched.
