import pandas as pd
from metric_forecaster import MetricForecaster

def main():
    print("Loading data_outage_22may.csv...")
    try:
        df = pd.read_csv("data_outage_22may.csv")
    except FileNotFoundError:
        print("Could not find data_outage_22may.csv")
        return

    # Ensure Timestamp is datetime and sort
    df['date_time'] = pd.to_datetime(df['date_time'])
    df = df.sort_values('date_time').reset_index(drop=True)
    
    print(f"Total rows in dataset: {len(df)}")
    
    # We want to predict the very last row.
    actual_last_row = df.iloc[[-1]]
    
    # To predict the last row (index N-1) with a 1-minute horizon,
    # we must use row N-2 as the input feature vector.
    # To prevent the model from seeing the last row during training, 
    # we must drop the last row completely from the training dataframe.
    # In MetricForecaster, if we pass a dataframe, it internally creates 
    # the target by shifting by -horizon.
    # So if we pass df.iloc[:-1], the last row in this train_df is N-2.
    # Its target would be N-1 (which is missing/NaN since we sliced it off, 
    # or actually shift(-1) of df.iloc[:-1] makes the last target NaN, 
    # which the forecaster automatically drops!).
    # So passing df.iloc[:-1] perfectly hides row N-1 from training.
    
    train_df = df.iloc[:-1].copy()
    print(f"Training on {len(train_df)} rows to completely hide the last row...")

    # We need a 1-minute horizon to predict the next minute
    forecaster = MetricForecaster(horizons=[1])
    
    # Train (we'll set val_fraction=0.1 just for early stopping)
    print("\nTraining the 1-minute horizon models (this might take a few seconds)...")
    forecaster.train(train_df, timestamp_col='date_time', verbose=True, val_fraction=0.1)
    
    # Now, forecast the next minute using the training dataframe 
    # (which ends at row N-2). The forecast() method automatically takes 
    # the very last row of the provided history as the input vector.
    print("\nPredicting the last minute...")
    predictions = forecaster.forecast(train_df, timestamp_col='date_time')
    
    pred_1m = predictions[1]  # The 1-minute horizon predictions
    
    # Compare against actuals
    print("\n" + "="*50)
    print("RESULTS: PREDICTED vs ACTUAL (Last Minute of 22 May Outage)")
    print("="*50)
    print(f"{'Metric':<25} | {'Predicted':<12} | {'Actual':<12} | {'Diff %':<10}")
    print("-" * 65)
    
    for metric in forecaster.metrics:
        if metric in actual_last_row.columns:
            pred_val = pred_1m[metric]
            actual_val = actual_last_row[metric].values[0]
            
            # calculate diff
            diff = pred_val - actual_val
            if actual_val != 0:
                diff_pct = (diff / actual_val) * 100
            else:
                diff_pct = float('inf') if diff > 0 else 0.0
                
            print(f"{metric:<25} | {pred_val:<12.4f} | {actual_val:<12.4f} | {diff_pct:>8.2f}%")

if __name__ == "__main__":
    main()
