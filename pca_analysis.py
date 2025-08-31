# Principal Component Analysis (PCA) on the Breast Cancer Wisconsin Dataset
# BANG420 - Milestone Assignment 2

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. CREATE OUTPUT DIRECTORY
# This ensures the output folder exists, even if running for the first time
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
print(f" Output directory '{output_dir}' is ready.\n")

# 2. LOAD AND EXPLORE THE DATASET
print("Step 1: Loading the breast cancer dataset...")
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
feature_names = cancer.feature_names
target_names = cancer.target_names

# Create a DataFrame
df = pd.DataFrame(X, columns=feature_names)
df['target'] = y
df['diagnosis'] = df['target'].map({0: 'Malignant', 1: 'Benign'})

# Save dataset info to a text file
with open(os.path.join(output_dir, 'dataset_info.txt'), 'w') as f:
    f.write("BREAST CANCER WISCONSIN DATASET INFORMATION\n")
    f.write("============================================\n\n")
    f.write(f"Shape of feature data (X): {X.shape}\n")
    f.write(f"Shape of target data (y): {y.shape}\n")
    f.write(f"Target classes: {target_names}\n\n")
    f.write("First 5 rows of the target (y): " + str(y[:5]) + "\n\n")
    f.write("ALL FEATURE NAMES:\n")
    for i, name in enumerate(feature_names):
        f.write(f"{i+1:2d}. {name}\n")

print(" Dataset loaded. Information saved to 'output/dataset_info.txt'.\n")

# 3. STANDARDIZE THE DATA
print("Step 2: Standardizing the data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save mean and std of original data for reference
scaler_info = pd.DataFrame({
    'Feature': feature_names,
    'Mean (before scaling)': scaler.mean_,
    'Std (before scaling)': scaler.scale_
})
scaler_info.to_csv(os.path.join(output_dir, 'scaling_info.csv'), index=False)
print(" Data standardized. Scaling details saved to 'output/scaling_info.csv'.\n")

# 4. PERFORM PCA
print("Step 3: Performing PCA and reducing to 2 components...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create DataFrame for PCA results
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['diagnosis'] = df['diagnosis']
pca_df['target'] = y

# Save PCA results to CSV
pca_df.to_csv(os.path.join(output_dir, 'pca_results.csv'), index=False)

# Calculate explained variance
explained_variance = pca.explained_variance_ratio_
total_variance = explained_variance.sum()

# Save PCA details to a text file
with open(os.path.join(output_dir, 'pca_analysis.txt'), 'w') as f:
    f.write("PRINCIPAL COMPONENT ANALYSIS RESULTS\n")
    f.write("====================================\n\n")
    f.write(f"Variance explained by PC1: {explained_variance[0]:.4f} ({explained_variance[0]:.2%})\n")
    f.write(f"Variance explained by PC2: {explained_variance[1]:.4f} ({explained_variance[1]:.2%})\n")
    f.write(f"Total variance captured by 2 components: {total_variance:.4f} ({total_variance:.2%})\n\n")
    f.write("PCA components (loadings) have been saved to 'pca_results.csv'\n")

print(" PCA complete. Results saved to 'output/pca_results.csv' and 'output/pca_analysis.txt'.\n")

# 5. VISUALIZE PCA RESULTS
print("Step 4: Generating visualizations...")
plt.figure(figsize=(12, 5))

# Plot 1: PCA Scatter Plot
plt.subplot(1, 2, 1)
sns.scatterplot(x='PC1', y='PC2', hue='diagnosis', data=pca_df, palette='viridis', s=50, alpha=0.8)
plt.title('PCA: Breast Cancer Dataset (2 Components)')
plt.xlabel(f'PC1 ({explained_variance[0]:.2%} variance)')
plt.ylabel(f'PC2 ({explained_variance[1]:.2%} variance)')
plt.legend(title='Diagnosis')
plt.grid(True, alpha=0.3)

# Plot 2: Variance Explained Plot
plt.subplot(1, 2, 2)
components = ['PC1', 'PC2']
variance = explained_variance * 100
colors = ['#1f77b4', '#ff7f0e']
bars = plt.bar(components, variance, color=colors, alpha=0.7)
plt.title('Variance Explained by Principal Components')
plt.ylabel('Variance Explained (%)')
plt.ylim(0, 50)

# Add value labels on bars
for bar, value in zip(bars, variance):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'{value:.1f}%', ha='center', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'pca_visualization.png'), dpi=300, bbox_inches='tight')
plt.close()  # Close the figure to avoid display if running in some environments
print(" Visualizations saved to 'output/pca_visualization.png'.\n")

# 6. LOGISTIC REGRESSION ON PCA COMPONENTS
print("Step 5: Implementing Logistic Regression on PCA components...")
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42, stratify=y)

logreg_model = LogisticRegression(random_state=42)
logreg_model.fit(X_train, y_train)

y_pred = logreg_model.predict(X_test)
y_pred_proba = logreg_model.predict_proba(X_test)[:, 1]  # Probability of class 1 (Benign)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

# Save model predictions and probabilities
test_results = pd.DataFrame({
    'PC1': X_test[:, 0],
    'PC2': X_test[:, 1],
    'True_Label': y_test,
    'Predicted_Label': y_pred,
    'Probability_Benign': y_pred_proba
})
test_results['True_Diagnosis'] = test_results['True_Label'].map({0: 'Malignant', 1: 'Benign'})
test_results['Predicted_Diagnosis'] = test_results['Predicted_Label'].map({0: 'Malignant', 1: 'Benign'})
test_results.to_csv(os.path.join(output_dir, 'logistic_regression_predictions.csv'), index=False)

# Save model performance metrics
with open(os.path.join(output_dir, 'model_performance.txt'), 'w') as f:
    f.write("LOGISTIC REGRESSION PERFORMANCE METRICS\n")
    f.write("========================================\n\n")
    f.write(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(conf_matrix, formatter={'int': lambda x: f"{x:4d}"}))
    f.write("\n\nClassification Report:\n")
    f.write(f"Precision (Malignant): {class_report['malignant']['precision']:.4f}\n")
    f.write(f"Recall (Malignant):    {class_report['malignant']['recall']:.4f}\n")
    f.write(f"F1-Score (Malignant):  {class_report['malignant']['f1-score']:.4f}\n\n")
    f.write(f"Precision (Benign):    {class_report['benign']['precision']:.4f}\n")
    f.write(f"Recall (Benign):       {class_report['benign']['recall']:.4f}\n")
    f.write(f"F1-Score (Benign):     {class_report['benign']['f1-score']:.4f}\n\n")
    f.write(f"Model Coefficients: {logreg_model.coef_[0]}\n")
    f.write(f"Model Intercept:    {logreg_model.intercept_[0]}\n")

print(" Logistic regression complete. Results saved to 'output/' folder.\n")

# 7. FINAL SUMMARY
print("="*60)
print("ANALYSIS COMPLETE - SUMMARY")
print("="*60)
print(f" All outputs have been saved to the '{output_dir}/' folder:")
print(f"   • dataset_info.txt - Dataset information")
print(f"   • scaling_info.csv - Feature scaling details")
print(f"   • pca_analysis.txt - PCA variance explanation")
print(f"   • pca_results.csv - Transformed PCA data")
print(f"   • pca_visualization.png - PCA scatter plot")
print(f"   • logistic_regression_predictions.csv - Model predictions")
print(f"   • model_performance.txt - Performance metrics")
print()
print(f" PCA captured {total_variance:.2%} of total variance")
print(f" Logistic Regression Accuracy: {accuracy:.2%}")
print("="*60)