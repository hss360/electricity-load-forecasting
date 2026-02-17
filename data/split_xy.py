import numpy as np
import pandas as pd
import os
from pathlib import Path


current_path = Path.cwd()
parent_path = current_path.parent
input_path = parent_path / "src" / "data" / "processed" / "electricity_load_features.parquet"
output_path_x = parent_path / "src" / "data" / "processed" /"features"/"X.parquet"
output_path_y = parent_path / "src" / "data" / "processed" /"features"/"y.parquet"

def main( ):
    df=pd.read_parquet(input_path)
    lead_cols = [c for c in df.columns if "lead" in c]
    X=df.drop(columns=lead_cols)
    y=df[lead_cols]
    #the y is the lead columns becasue we are using the past 24-48 hours to predict the next 6 hours

    X.to_parquet(output_path_x)
    y.to_parquet(output_path_y)

if __name__ =='__main__':
    main()