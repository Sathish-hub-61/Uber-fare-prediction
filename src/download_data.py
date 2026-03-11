import urllib.request
import os
import zipfile

def download_dataset():
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "uber.csv")
    
    if os.path.exists(csv_path):
        print(f"Dataset already exists at {csv_path}")
        return

    # Attempt to download from a common github repository mirrors
    url = "https://raw.githubusercontent.com/ycboss/Uber-Fare-Prediction/main/uber.csv"
    
    try:
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, csv_path)
        print("Download complete!")
    except Exception as e:
        print(f"Failed to download from github raw URL: {e}")
        print("Please download 'Uber Fares Dataset' manually from Kaggle (https://www.kaggle.com/datasets/yasserh/uber-fares-dataset) and extract 'uber.csv' into the 'data/' folder.")

if __name__ == "__main__":
    download_dataset()
