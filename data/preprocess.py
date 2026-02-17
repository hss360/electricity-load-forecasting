from pathlib import Path
import pandas as pd
import numpy as np

current_path = Path.cwd()
parent_path = current_path.parent
input_path = parent_path / "src" / "data" / "processed" / "electricity_load_raw.parquet"
output_path = parent_path / "src" / "data" / "processed" / "electricity_load_processed.parquet"


def main():
    
    df=pd.read_parquet(input_path)
    
    if not isinstance(df.index,pd.DatetimeIndex):
        raise TypeError("Index must be in the datetime index")
    
    df=df.apply(pd.to_numeric,errors="coerce")
    df=df.replace('',np.nan)

    print(f'There are {df.isna().sum().sum()} null values in all data entries before transformation of data')
    df =df.dropna(how="all")
    print(f'There are {df.isna().sum().sum()} null values in all data entries after transformation of data')
    df.to_parquet(output_path)

if __name__ == '__main__':
    main()
