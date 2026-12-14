# Heart Disease Classification

A small, reproducible scikit-learn logistic regression project using `data/heart.csv`.

## Run

```bash
python -m pip install -r requirements.txt
python src/train.py
```

The script reads settings from `params.yml`, writes the trained pipeline to `models/heart_logistic_regression.joblib`, and saves evaluation metrics to `models/metrics.json`.

`target` is the prediction label. The model uses a stratified train/test split, standardizes numeric inputs, and reports accuracy, precision, recall, F1, and a confusion matrix.
