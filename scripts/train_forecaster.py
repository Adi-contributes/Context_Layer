import pandas as pd
from metric_forecaster import MetricForecaster

print("Loading data...")
df = pd.read_csv("ews_features_dataset.csv")

print("Training MetricForecaster...")
forecaster = MetricForecaster()
forecaster.train(df, verbose=True)

save_path = "models/forecaster"
print(f"Saving to {save_path}...")
forecaster.save(save_path)
print("Done.")
