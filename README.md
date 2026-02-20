# COSC 4P96 - Assignment 1: Semi-Supervised Learning Pipeline
This project implements a complete machine learning pipeline for image classification on the Fashion-MNIST dataset, transitioning from supervised to semi-supervised learning.

## Installation
To run the code, you need to install the following Python libraries. I recommend using a virtual environment or Conda.

### Quick Install
You can install all dependencies at once using the following command:
```bash
pip install torch torchvision numpy pandas matplotlib scipy
```

### Dependency Details
- `torch` & `torchvision`: Core deep learning framework used for the neural network, data loading, and GPU acceleration.
- `numpy`: Used for numerical operations and array manipulation.
- `pandas`: Used for managing and saving experimental results (CSVs).
- `matplotlib`: Used for generating project plots and visualizations.
- `scipy`: Used for statistical analysis (specifically the paired t-test in Stage 5).

## Running the Code
Once the dependencies are installed, you can execute the pipeline by running:
```bash
python main.py
```

The script will automatically:
1. Download the Fashion-MNIST dataset if not present.
2. Run through all 5 Stages (and bonus experiments).
3. Save results to the `results/` directory as CSV files and PNG plots.
4. Print progress and statistics to the console.

## Project Structure
- `main.py`: The main entry point containing the data pipeline, model architecture, and experimental stages.
- `report.tex`: The LaTeX source for the assignment report.
- `results/`: Directory containing generated CSVs and plots.
- `stage1_stats.txt`: Summary of dataset statistics.
