# src/data_prep.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data(csv_path, output_dir="../data/splits", test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print("Data splits saved at", output_dir)
