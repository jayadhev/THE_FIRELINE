\# THE FIRELINE – Wildfire Intelligence System



\## Project Overview

THE FIRELINE is a wildfire monitoring and simulation platform designed to analyse environmental conditions, simulate wildfire spread, monitor fire risk and support firefighting decision-making.



The project combines environmental datasets, weather information, thermal observations, wildfire simulation and an interactive web dashboard.



\## Main Features

\- Interactive wildfire monitoring dashboard.

\- 64 × 64 wildfire simulation grid.

\- Official and demo dataset modes.

\- Environmental data processing and integration.

\- Weather and thermal sensor data fusion.

\- Rule-based wildfire risk assessment.

\- Fire spread simulation.

\- Simulation statistics and history.

\- CSV report generation.



\## Technology Stack

\- Python

\- Flask

\- Pandas

\- NumPy

\- HTML

\- CSS

\- JavaScript



\## Project Structure

```text

THE\_FIRELINE/

├── app.py

├── config.py

├── requirements.txt

├── README.md

├── data/

│   ├── demo/

│   └── official/

├── modules/

│   ├── official\_data\_loader.py

│   ├── official\_environment\_builder.py

│   ├── official\_sensor\_fusion.py

│   ├── official\_simulation\_adapter.py

│   ├── official\_thermal\_loader.py

│   ├── official\_weather\_fusion.py

│   ├── official\_weather\_loader.py

│   └── simulation.py

├── outputs/

│   └── official\_simulation\_CAL01\_step18.csv

├── static/

│   ├── css/

│   └── js/

├── templates/

└── test\_official\_simulation.py

```



\## Installation



1\. Clone the repository.

2\. Open the project directory.

3\. Create and activate a Python virtual environment.

4\. Install dependencies.



```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



\## Running the Application



\### Demo Mode



```bash

python app.py

```



\### Official Dataset Mode (Windows CMD)



```cmd

set FIRELINE\_DATA\_MODE=OFFICIAL

python app.py

```



Open the dashboard:



http://127.0.0.1:5000



\## Official Dataset



The project includes the CAL01 wildfire dataset and associated terrain, weather, thermal and historical reference files.



The official data integration currently uses CAL01 Checkpoint 18 as an environmental snapshot.



\## Important Limitations



\- The current wildfire simulation uses simplified fire-spread rules.

\- Risk assessment is rule-based and is not a validated AI prediction model.

\- Thermal observations are integrated into the environment dataset but are not currently used by the fire-spread engine.

\- Fuel density is used as a fuel-availability proxy.

\- Interpolated weather values are estimates, not direct measurements at every grid cell.

\- Simulation results are experimental and should not be used for real-world emergency decisions.



\## Team Development



This project is developed collaboratively. Individual modules for risk prediction, firefighting agents and resource optimisation will be integrated as development progresses.



\## Project Status



Core official dataset processing, environmental integration, simulation compatibility and Flask dashboard APIs have been tested.



