"""
Data Preparation and Feature Engineering for Uber Fare Prediction
"""
import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt

def load_data(filepath):
    """Load the Uber dataset"""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} records")
    return df

def handle_missing_values(df):
    """Handle missing values in the dataset"""
    print(f"Missing values before: {df.isnull().sum().sum()}")
    df = df.dropna()
    print(f"Missing values after: {df.isnull().sum().sum()}")
    return df

def remove_invalid_records(df):
    """Remove invalid records such as negative fares and unrealistic passenger counts"""
    # Remove negative fares
    initial_len = len(df)
    df = df[df['fare_amount'] > 0]
    print(f"Removed {initial_len - len(df)} negative fare records")
    
    # Remove passenger counts outside range 1-6
    initial_len = len(df)
    df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]
    print(f"Removed {initial_len - len(df)} invalid passenger count records")
    
    return df

def convert_datetime(df):
    """Convert pickup_datetime to datetime and extract features"""
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'])
    df['hour'] = df['pickup_datetime'].dt.hour
    df['day'] = df['pickup_datetime'].dt.day
    df['month'] = df['pickup_datetime'].dt.month
    return df

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    Returns distance in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    return c * r

def calculate_distance(df):
    """Calculate distance between pickup and dropoff coordinates"""
    df['distance_km'] = df.apply(
        lambda row: haversine_distance(
            row['pickup_latitude'], 
            row['pickup_longitude'],
            row['dropoff_latitude'], 
            row['dropoff_longitude']
        ), 
        axis=1
    )
    return df

def remove_unrealistic_distances(df):
    """Remove unrealistic distances greater than 100 km"""
    initial_len = len(df)
    df = df[df['distance_km'] <= 100]
    print(f"Removed {initial_len - len(df)} unrealistic distance records")
    return df

def drop_unused_columns(df):
    """Drop unused columns such as key and Unnamed: 0"""
    columns_to_drop = ['key', 'Unnamed: 0']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
    return df

def prepare_data(filepath):
    """
    Main function to prepare the data
    Returns cleaned and feature-engineered dataframe
    """
    print("=" * 50)
    print("Starting Data Preparation")
    print("=" * 50)
    
    # Load data
    df = load_data(filepath)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove invalid records
    df = remove_invalid_records(df)
    
    # Convert datetime and extract features
    df = convert_datetime(df)
    
    # Calculate distance using Haversine formula
    df = calculate_distance(df)
    
    # Remove unrealistic distances
    df = remove_unrealistic_distances(df)
    
    # Drop unused columns
    df = drop_unused_columns(df)
    
    print("=" * 50)
    print("Data Preparation Complete")
    print(f"Final dataset shape: {df.shape}")
    print("=" * 50)
    
    return df

if __name__ == "__main__":
    # Test the data preparation
    df = prepare_data('../data/uber.csv')
    print(df.head())
    print(df.info())
