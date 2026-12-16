# unsupervised-learning

## Introduction

This project sets up a Python environment for conducting unsupervised learning experiments using:

* **MOMENT** (a time-series foundation model)
* **3W Toolkit** (utilities for the Petrobras 3W dataset)

The main goal is to fine-tune MOMENT using unlabeled data similar to the **3W Dataset** for signal reconstruction. The underlying assumption is that when the model encounters anomalous data, its reconstruction will deviate from the actual signal, indicating a possible failure.

The model will be validated and tested using the labeled **3W Dataset**.

## Prerequisites

Before getting started, make sure that **uv** is installed by following the [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

**uv** will be used to manage the Python virtual environment and dependencies, ensuring a reproducible development environment.

## Environment setup

Open a prompt window in this repository folder and run the following commands according to your operating system:

- ### Linux / macOS (terminal):

```bash
uv venv .venv
source .venv/bin/activate
```

- ### Windows (cmd):

```bash
uv venv .venv
.venv\Scripts\activate.bat
```

- ### Windows (PowerShell):

```bash
uv venv .venv
.venv\Scripts\Activate.ps1
``` 

- ### Windows (Bash):

```bash
uv venv .venv
source .venv/Scripts/activate
```

Now, use this command to setup the virtual environment with the dependencies specified in the [pyproject.toml](pyproject.toml):

```bash
uv sync --all-extras
```

## Verifying the installation

You can quickly test that everything is working:

```bash
python - << 'EOF'
import momentfm
import ThreeWToolkit
from importlib.metadata import version

print("Setup successful")
print("MOMENT version:", version('momentfm'))
print("3W Toolkit version:", ThreeWToolkit.__version__)
EOF
```

## Downloading the 3W Dataset

To download the **3W Dataset 2.0.0**, open a new prompt window in this repository folder and activate the virtual environment. Then run the script:

```bash
python utils/dataset_download.py
```

The dataset will be downloaded in `3W` folder.

## Running an experiment

To run an experiment, first you must create a YAML file with the parameters that will be used. Check `experiments/experiment_001.yml` for reference. After that, run the following command:

```bash
python script.py --config experiments/<experiment-name>.yml
```

For long-running experiments, especially when connected to a remote server via SSH, it is recommended to use nohup to keep the process running even if the SSH connection is interrupted or closed.

For example:

```bash
nohup python -u script.py --config experiments/<experiment-name>.yml > logs/<experiment-name>.log 2>&1 < /dev/null &
```

The output will be redirected to a log file, allowing you to monitor the experiment without keeping the SSH session open.

To follow the log in real time, use:

```bash
tail -f logs/<experiment-name>.log
```

Press Ctrl+C to stop following the log. This will not terminate the experiment itself.

## Running multiple experiments sequentially

Simply run the following command in terminal:

```bash
nohup bash -c '
python -u run.py --config experiments/experiment_001.yaml > logs/experiment_001.log 2>&1 ;
python -u run.py --config experiments/experiment_002.yaml > logs/experiment_002.log 2>&1 ;
python -u run.py --config experiments/experiment_003.yaml > logs/experiment_003.log 2>&1
' > logs/runner.log 2>&1 < /dev/null &
```

To check the progress in an individual experiment:

```bash
tail -f logs/experiment_001.log
```

To check the coordinator progress:

```bash
tail -f logs/runner.log
```


## Troubleshooting

If you encounter `ModuleNotFoundError` or need to install an additional package in the virtual environment, use the following command:

```bash
uv add <package>
```

This will add the package to the project's dependencies and update the environment accordingly.