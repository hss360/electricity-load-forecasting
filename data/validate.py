import pandas as pd
import numpy as np

from pathlib import Path

current_path = Path.cwd()
parent_path = current_path.parent
input_path = parent_path / "src" / "data" / "processed" / "electricity_load_processed.parquet"

def main():
    df=pd.read_parquet(input_path)

    #checking the datetime index (df.index)
    if not isinstance(df.index,pd.DatetimeIndex):
        raise TypeError("The index column is not a Date Time index")
    
    #checking the datetime column to see if there are repeated time columns or monotonic
    if not df.index.is_monotonic_increasing:
        raise ValueError("The datetime index is not in sequence.")
    if not df.index.is_unique:
        raise ValueError("There are multiple same time steps")
    
    #Checking for null rows again
    null_rows = df.isna().all(axis=1).sum()
    if null_rows>0:
        raise ValueError(f"There are {null_rows} null rows in this dataframe")
    
    print(f"Validation stage passed. The shape of the dataframe is as such {df.shape}")


if __name__ =="__main__":
    main()


    
