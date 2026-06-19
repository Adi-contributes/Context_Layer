import pandas as pd
from metric_forecaster import MetricForecaster

def main():
    print("Loading dataset and model...")
    df = pd.read_csv("ews_features_dataset.csv")
    forecaster = MetricForecaster.load("models/forecaster")

    # Take the last 60 minutes of the dataset as our "current" state
    print("Extracting recent history (last 60 rows)...")
    recent_history = df.tail(60).copy()

    # The forecast method returns predictions. We'll ask it to predict the next 60 minutes.
    print("Predicting the next 1 hour (60 minutes)...")
    predictions = forecaster.forecast(recent_history)
    
    # Convert predictions to a DataFrame for nice formatting
    pred_df = pd.DataFrame(predictions)
    
    # Let's add a "Minute_Ahead" column for clarity
    pred_df.insert(0, 'Minute_Ahead', range(1, len(pred_df) + 1))
    
    print("\n--- First 10 Minutes of Prediction ---")
    print(pred_df.head(10).to_string(index=False))
    
    print("\n...\n")
    
    print("--- Last 10 Minutes of Prediction (Approaching 1 Hour) ---")
    print(pred_df.tail(10).to_string(index=False))

if __name__ == "__main__":
    main()
