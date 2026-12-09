# MotorValue · Used-Car Price Estimator

A local Python and HTML project for comparing used-car prices in India. Enter vehicle details to get an estimate, add a seller's asking price, or compare two vehicles. The interface works on desktop and mobile.

## Run on Windows

Open PowerShell in the extracted folder containing app.py. Use the installed 64-bit Python 3.11 to create a fresh environment:

~~~powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv311\Scripts\python.exe app.py
~~~

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and keep PowerShell running. Press Ctrl+C to stop the app. If the port is busy, start it with app.py --port 8001 and open port 8001 instead. The project includes the files required for estimation. Python 3.12 can also be used by changing the Python version and environment directory in the setup commands.

## Try it out

1. Select **2018 Maruti petrol**, then click **Estimate price**. The included example returns **₹4,30,460**.
2. Enter an asking price of **450000** and estimate again. The page shows **₹19,540 above** the estimate.
3. Open **Add Car B for comparison** and click **Compare cars**. You’ll see both estimates and their difference.
4. Choose **Download estimates (CSV)** to save the results.

The estimates use historical CarDekho data. Use the reference prices alongside comparable listings, a vehicle inspection, and expected ownership costs.

## Project files

| File | Purpose |
| --- | --- |
| app.py | Runs the local web app, handles forms and prepares the estimate or CSV. |
| index.html | Contains the responsive page, form, and styles. |
| train.py | Recreates the supplied estimator if you want to explore the Python code further. |
| outputs/ | Contains the files the app reads at startup. |

The raw training data is optional for running the app. To retrain, extract the original CSV to data/CAR DETAILS FROM CAR DEKHO.csv and run the training script in the same environment. [CarDekho vehicle dataset](https://www.kaggle.com/nehalbirla/vehicle-dataset-from-cardekho)
