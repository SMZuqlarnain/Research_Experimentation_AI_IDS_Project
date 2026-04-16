import pandas as pd
import os

# Path to your data directory
data_dir = 'data'
output_file = 'data/combined_dataset.csv'

# Get all CSV files except the empty dataset.csv
csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

print(f"Found {len(csv_files)} CSV files to combine")

# Combine all files
combined_df = pd.DataFrame()
for file in csv_files:
    print(f"Loading {file}...")
    file_path = os.path.join(data_dir, file)
    df = pd.read_csv(file_path)
    combined_df = pd.concat([combined_df, df], ignore_index=True)
    print(f"  Added {len(df)} rows. Total rows: {len(combined_df)}")

# Save to combined file
combined_df.to_csv(output_file, index=False)
print(f"\nCombined dataset saved to {output_file}")
print(f"Total rows: {len(combined_df)}")
print(f"Total columns: {len(combined_df.columns)}")