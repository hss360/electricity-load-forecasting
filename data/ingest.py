import pandas as pd
import numpy as np

from pathlib import Path

current_path = Path.cwd()
parent_path = current_path.parent
raw_path = parent_path / "src" / "data" / "raw" / "LD2011_2014.txt"
out_path = parent_path / "src" / "data" / "processed" / "electricity_load_raw.parquet"

def load_raw(path=raw_path):
    df = pd.read_csv(path,sep=";",decimal=",",parse_dates=[0],index_col=0,low_memory=False)
    df=df.sort_index()
    #sorting based on time
    return df

def checking_time_column(df:pd.DataFrame):
    if not df.index.is_monotonic_increasing:
        raise ValueError('Time index is not monotonic increasing')
    print('The dataframe time column is monotonic')
    if not df.index.is_unique:
        raise ValueError('There are repeated time steps')
    print('The dataframe time column has not repeated time steps\n')
    
    freq = df.index.inferred_freq
    print(f'The inferrred frequency of the dataframe is {freq}')
    return df

def cleaning_data(df:pd.DataFrame):
    df = df.apply(pd.to_numeric,errors="coerce")
    df = df.dropna(how='all')
    return df

def ingest_pipeline():
    df = load_raw(raw_path)
    df = checking_time_column(df)
    df = cleaning_data(df)
    df.to_parquet(out_path,engine="pyarrow")
    print(f"The data has been saved to {out_path}. Shape of the dataframe is {df.shape}")
    
if __name__ == "__main__":
    ingest_pipeline()




    
