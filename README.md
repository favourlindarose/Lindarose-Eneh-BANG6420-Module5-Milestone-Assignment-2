# Milestone 2: Principal Component Analysis (PCA)

## Project Description
This project implements Principal Component Analysis (PCA) on the Breast Cancer Wisconsin dataset from `sklearn.datasets` to reduce dimensionality from 30 features to 2 principal components. It optionally includes a logistic regression model to demonstrate the utility of the reduced components for prediction.

## How to Run the Code
1. Ensure you have Python installed.
2. Install required libraries: `pip install numpy pandas matplotlib scikit-learn seaborn`
3. Run the script: `python pca_analysis.py`

## What Happens When You Run
The script will:

Create an output folder if it doesn't exist

Load and preprocess the breast cancer dataset

Perform PCA dimensionality reduction

Generate visualizations and analysis files

Train and evaluate a logistic regression model (bonus)

Save all results to the output folder

Print a summary of results to the console



## Files Included
- `pca_analysis.py`: ## The main Python script performing PCA and logistic regression.
- `README.md`: ## Your instructions file.
- `output`/ ## Generated output files (created after running) and this output houses all the results you wants to see however you have toopen the output file and see all the results generated those files are what i explained bellow
- `dataset_info.txt`: ## Basic information about the dataset structure and features
- `scaling_info.csv`: ## Details about feature standardization (mean, std)
- `pca_analysis.txt`: ## Variance explained by each principal component
- `pca_results.csv` : ## Transformed dataset with 2 PCA components + diagnosis labels
- `pca_visualization.png`: ## Scatter plot of PCA results + variance explained chart
- `logistic_regression_predictions.csv`: ## Model predictions and probabilities for test data
- `model_performance.txt`: ## Comprehensive performance metrics of the logistic regression model



## Results
- The two principal components explain approximately 63% of the total variance in the data.
- The visualization shows clear separation between malignant and benign tumors in 2D PCA space.
- The logistic regression model achieved an accuracy of ~95% on the test set, using only these 2 components.