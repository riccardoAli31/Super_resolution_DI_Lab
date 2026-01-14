import pandas as pd
from pathlib import Path

"""
# Path to your CSV
csv_path = Path("/p/project1/hai_1121/workspace_maxi/mydata_DLR/NAIP/UQ.csv")

df = pd.read_csv(csv_path)

if 'run' in df.columns:
    df = df.drop(columns=['run'])

# Group by image_name and compute mean and std
agg_mean = df.groupby('name').mean()
agg_std = df.groupby('name').std()

# Combine mean and std into one dataframe
agg_df = pd.concat([agg_mean.add_suffix('_mean'), agg_std.add_suffix('_std')], axis=1)

# Save aggregated CSV
output_path = csv_path.parent / "aggregated_UQ.csv"
agg_df.to_csv(output_path)
"""

import pandas as pd
from pathlib import Path

csv_path1 = Path("/p/project1/hai_1121/workspace_maxi/code/UQ/Forward_operator_comparison/metrics_no_noise.csv")
csv_path2 = Path("/p/project1/hai_1121/workspace_maxi/code/UQ/Forward_operator_comparison/metrics_noise.csv")

# Load CSVs
df1 = pd.read_csv(csv_path1)
df2 = pd.read_csv(csv_path2)

max_row = df1.loc[df1['ha_metric'].idxmax()] 
image_name = max_row['name']
max_value = max_row['ha_metric']

print(f"Maximum hr_matrics value: {max_value}")
print(f"Corresponding image name: {image_name}")

# Drop columns if they exist
cols_to_drop = [col for col in ["name", "run"] if col in df1.columns]
df1 = df1.drop(columns=cols_to_drop)
df2 = df2.drop(columns=cols_to_drop)

# Compute means
mean_no_noise = df1.mean()
mean_noise = df2.mean()

# Combine into one DataFrame
result = pd.DataFrame([
    mean_no_noise,
    mean_noise
], index=["Forwardmodel no noise", "Forwardmodel noise"])

print(result)

output_path = csv_path1.parent / "aggregated_metrics_forward.csv"
result.to_csv(output_path)

