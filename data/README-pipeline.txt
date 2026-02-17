Running sequentially:

 Ingest.py->

1-first getting the csv path as the input and reading the csv file
2-sorting the index of the csv file
3-Checking the time column of the data- checks if the time column is not monotnic or there are repeated time steps- if there are raises error if not prints out
4-Convers all columns to numeric - if not sets them as nan/null then drops the na
5-Function ingest_pipeline() that does 2,3,4 and then saves it to a parquet file in the output path


 preprocess.py->

1-Checks if the dataframe is time index- if not it fails
2-converts every column to numeric and any value that cant be converted - to be nan- and then dropped
3-Replaces the blank spaces with nan as well and then dropped in the pipeline 


 validate.py->
1- this validates the entire dataframe again - checks for the index column, whether its in sequence, no repeated time steps, and no null rows in the dataframe


 build_features.py->
1- reads the dataframe as df from the parquet file
2- gets the features year, month,day,hour,minute,day_of_week,is_weekend
3-converts the hours to hour and minutes
4-gets the lag datetime (from -24h to -48h) in intervals of 15 minutes (convert it to decimal) this becomes leg_time_kw
5-the lead of the kw (15mins - 6hours)


 split_xy.py->
1- splitting the featured data to y and x
2- y has the lead columns and x has the lag columns
3- this means that the -24h to -48h is the x values and it predicts the next 6 hours

 training_model.py
1- x train becomes 90 percent (first 90 percent)
2- y train becomes 90 percent (first 90 percent)
3- train the x_train and the y_train together
4-standard scaler to fit to the train data and apply it to the test data
5- train the model-> then save the run and metrics along with the scaler and the model to mlflow and locally as well as the run_id
6-training metrics would be saved into mlflow with the runs logged

evaluate_mode.py
1- load the features,scaler and model into the file
2-load the x_test and y_test
3-transform the x_test using the scaler file
4-get the prediction and actual y values then print the mae,mse,r2 
5-log the run id to mlflow as well and set the experiment to electricity-demand-forecast
6- mae,mse,r2  to be logged into mlflow


register_model.py
1- setting up the backend for the mlflow and setting the mlflow experiment as electricity demand forecast
2-Get the best run id by checking previous experiments - putting in the best_run_id manually first
3-it would be saved as /1/ first as for the name - electricity demand forecaster - if this is the first run of that name then it would by default be 1 (we'd be selecting from that experiement)
4- Takes a trained model stored in an MLflow run and registers it as a named, versioned model in the MLflow Model Registry.
6- basically promotes the best model as that name



predict.py
1-load the best model under "electricity-demand-forecaster"
2- get the scaler path from that run id 
3- do a sample prediction

run_pipeline.py
1-runs all .py files by importing the relevant ones and running them (from ingest import ingest_pipeline_ etc) all the way to evaluate
