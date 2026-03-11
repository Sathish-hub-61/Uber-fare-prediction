import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from math import radians, cos, sin, asin, sqrt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def haversine_distance(lon1, lat1, lon2, lat2):
    """
    Calculate the great circle distance in kilometers between two points 
    on the earth (specified in decimal degrees)
    """
    # convert decimal degrees to radians 
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

    # haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Radius of earth in kilometers
    return c * r

def main():
    print("--- Step 1: Data Preparation ---")
    data_path = os.path.join("..", "data", "uber.csv")
    if not os.path.exists(data_path):
        data_path = os.path.join("data", "uber.csv")
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please download it and place it in the data/ folder.")
        return

    # Load data
    df = pd.read_csv(data_path)
    print(f"Initial shape: {df.shape}")

    # Handle missing values
    df.dropna(inplace=True)

    # Remove invalid records
    df = df[df['fare_amount'] > 0]
    df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]

    # Convert pickup_datetime to datetime
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])

    # Extract hour, day, and month features
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day'] = df['pickup_datetime'].dt.day
    df['month'] = df['pickup_datetime'].dt.month

    # Drop unused columns
    if 'key' in df.columns:
        df.drop(columns=['key'], inplace=True)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    print(f"Shape after Step 1: {df.shape}")

    print("--- Step 2: Feature Engineering ---")
    # Apply Haversine distance
    df['distance_km'] = df.apply(lambda row: haversine_distance(
        row['pickup_longitude'], row['pickup_latitude'], 
        row['dropoff_longitude'], row['dropoff_latitude']
    ), axis=1)

    # Remove unrealistic distances greater than 100 km
    df = df[df['distance_km'] <= 100]
    df = df[df['distance_km'] > 0] # Removed 0 distance
    print(f"Shape after Step 2: {df.shape}")

    print("--- Step 3: Exploratory Data Analysis ---")
    viz_dir = os.path.join("..", "visualizations")
    if not os.path.exists(viz_dir):
         viz_dir = os.path.join("visualizations")
         os.makedirs(viz_dir, exist_ok=True)

    # 1. Fare distribution histogram
    print("Generating fare distribution plot...")
    plt.figure(figsize=(10, 6))
    sns.histplot(df['fare_amount'], bins=50)
    plt.title("Fare Amount Distribution")
    plt.savefig(os.path.join(viz_dir, "fare_distribution.png"))
    plt.close()
    print("Done fare distribution.")

    # 2. Passenger count distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(x='passenger_count', data=df)
    plt.title("Passenger Count Distribution")
    plt.savefig(os.path.join(viz_dir, "passenger_count_distribution.png"))
    plt.close()

    # 3. Pickup coordinate scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df['pickup_longitude'], df['pickup_latitude'], alpha=0.1, s=1)
    plt.xlim(-74.1, -73.7) # Focus on NYC area
    plt.ylim(40.6, 40.9)
    plt.title("Pickup Coordinates Scatter Plot (NYC Area)")
    plt.savefig(os.path.join(viz_dir, "pickup_scatter.png"))
    plt.close()

    # 4. Distance vs fare scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df['distance_km'], df['fare_amount'], alpha=0.3, s=2)
    plt.xlabel('Distance (km)')
    plt.ylabel('Fare Amount')
    plt.title("Distance vs Fare Amount")
    plt.savefig(os.path.join(viz_dir, "distance_vs_fare.png"))
    plt.close()

    # 5. Correlation heatmap
    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.savefig(os.path.join(viz_dir, "correlation_heatmap.png"))
    plt.close()
    print(f"Visualizations saved to {viz_dir}")

    print("--- Step 4: Model Training ---")
    features = [
        'pickup_latitude', 'pickup_longitude', 
        'dropoff_latitude', 'dropoff_longitude', 
        'passenger_count', 'hour', 'day', 'month', 'distance_km'
    ]
    target = 'fare_amount'

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    }

    results = []
    best_model = None
    best_rmse = float('inf')

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        
        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae
        })
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    results_df = pd.DataFrame(results)
    print("\n--- Model Performance Comparison ---")
    print(results_df.to_string(index=False))

    print(f"\nBest Model selected: {results_df.loc[results_df['RMSE'].idxmin()]['Model']} with RMSE: {best_rmse:.4f}")

    print("--- Step 5: Save Model ---")
    model_dir = os.path.join("..", "model")
    if not os.path.exists(model_dir):
         model_dir = os.path.join("model")
         os.makedirs(model_dir, exist_ok=True)
         
    model_path = os.path.join(model_dir, "uber_fare_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
