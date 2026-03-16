### DVC pipeline : 
- A DVC pipeline organizes your project into stages (steps like data preprocessing, training, evaluation) and tracks their dependencies and outputs so that the workflow can be reproduced and rerun efficiently.
- if no 'deps' are modified , it uses cache memory to run saving memory & time

- download imdb_dataset from kaggel :
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

- rename dataset to imdb_dataset.csv
- move dataset into ./data
- create conda env
- pip install -r requirements.txt (if needed)

cmds : 
- git init
- dvc init 
- dvc dag           # will generate Dependency Graph
- dvc repro         # runs pipeline
