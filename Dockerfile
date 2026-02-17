FROM python:3.11-slim 
#Start with a pre-built Linux machine that has Python 3.11 installed
WORKDIR /app
#Create a folder called /app inside the container and make it the working directory -We're in /app
COPY data/requirements.txt .
#Copy requirements.txt from my local data/ folder into the container's current directory
#(/app)." The . means "here" — the current WORKDIR.
RUN pip install --no-cache-dir -r requirements.txt
#Inside the container, install all the Python packages." --no-cache-dir means don't save the 
#download cache — keeps the image smaller. This runs once during build, not every time you start the container
COPY data/*.py ./data/
#Copy all Python scripts from my local data/ folder into /app/data/ inside the container
#This is your ingest, preprocess, train, evaluate, etc
RUN mkdir -p src/data/raw src/data/processed/features src/models
#The current path is /app - and using the -p notation creates the parent folders automatically, if we did mkdir
# src/data/raw would failt because src/ and src/data do not exist yet- this creates the folders on all 3 levels
#Doesn't error if the folder already exists. Without -p, running mkdir on an existing folder throws an error

WORKDIR /app/data
#Switch into /app/data/
CMD ["python", "run_pipeline.py"]
#When someone runs this container, execute this command by default."
#This is what happens when you do docker run electricity-forecast
