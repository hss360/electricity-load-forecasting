import numpy as np
import pandas as pd
import os
from pathlib import Path


current_path = Path.cwd()
parent_path = current_path.parent
input_path = parent_path / "src" / "data" / "processed" / "electricity_load_processed.parquet"
output_path = parent_path / "src" / "data" / "processed" / "electricity_load_features.parquet"

def main():
    #reading the dataframe
    df = pd.read_parquet(input_path)
    df_one_customer = df[[df.columns[0]]].copy()
    df_one_customer['year']=df.index.year
    df_one_customer['month']=df.index.month
    df_one_customer['day']=df.index.day
    df_one_customer['hour']=df.index.hour
    df_one_customer['minute']=df.index.minute
    df_one_customer['dayofweek']=df.index.dayofweek
    df_one_customer['is_weekend']=df_one_customer['dayofweek'].isin([5,6]).astype(int)

    def convert_to_hoursandmin(x):
        hour=x//60
        minutes = x%60
        return f'{hour}h_{minutes}mins'
    
    col= df_one_customer.columns[0]
    for i in range(96, 193):
        total_minutes = i * 15#total minutes goes from (96 *15= 1440 = 24 hours to 192 x15 =2880 = 48hours)
        #therefore lag of 24 hours to 48 hours
        time_lag=convert_to_hoursandmin(total_minutes)#every 15min gap from 24 hours to 48 hours converted to hour
        #and thats the lag
        df_one_customer[f'lag_{time_lag}_kw'] = df_one_customer[col].shift(i)

    col=df_one_customer.columns[0]
    for i in range(1, (4*6)+1):
        total_minutes = i * 15
        time_lead=convert_to_hoursandmin(total_minutes)
        df_one_customer[f'lead_{time_lead}_kw'] = df_one_customer[col].shift(-i)
        #so basically 24-48 hour time lag and a 6 hour time lead

    print(f"The number of null rows now are {df_one_customer.isna().sum().sum()}\n Dropping null rows now")
    df_one_customer=df_one_customer.dropna()
    df_one_customer.to_parquet(output_path)

if __name__ =='__main__':
    main()