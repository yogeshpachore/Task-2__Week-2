# Task-2: Temporal Feature Engineering

## Objective

Engineer temporal features using moving averages, exponentially weighted means, and rolling window statistics to capture temporal trends and applicant performance stability over time.

## Dataset

Input dataset:

`Admission_Predict_2022_2026_600_extra_indian_universities(4).csv`

The dataset contains applicant admission information across the years 2022 to 2026.

## Features Created

The notebook creates the following types of temporal features:

- 3-year moving averages
- Exponentially weighted means (EWM)
- Rolling standard deviation
- Rolling minimum
- Rolling maximum
- Year-over-year performance changes
- Past-only temporal features

The main performance variables used are:

- GRE Score
- TOEFL Score
- CGPA
- SOP
- LOR

## Process

1. Load the admission prediction dataset.
2. Clean the column names.
3. Inspect the dataset and check missing values.
4. Convert numerical and year columns to appropriate numeric types.
5. Sort the records chronologically.
6. Aggregate applicant performance by year.
7. Calculate 3-year moving averages.
8. Calculate exponentially weighted means.
9. Calculate rolling standard deviation to measure performance stability.
10. Calculate rolling minimum and maximum values.
11. Calculate year-over-year changes to capture performance trends.
12. Create past-only temporal features using `shift(1)` to reduce temporal data leakage.
13. Merge the engineered temporal features back into the applicant-level dataset.
14. Inspect the newly created features and missing values.
15. Visualize CGPA trends, moving averages, EWM, and rolling stability.
16. Analyze correlations between original and engineered features.
17. Save the final engineered dataset.

## Why These Features Are Used

### Moving Average

A moving average smooths short-term fluctuations and captures the recent historical trend.

### Exponentially Weighted Mean

EWM gives greater importance to more recent observations, allowing recent admission trends to have more influence.

### Rolling Standard Deviation

Rolling standard deviation measures performance stability. Lower variation indicates more stable performance, while higher variation indicates greater fluctuation.

### Rolling Minimum and Maximum

These features capture the recent performance range.

### Year-over-Year Change

The change features indicate whether average applicant performance is increasing, decreasing, or remaining relatively stable.

### Past-Only Features

Past-only features use previous years rather than current or future information. This is important for predictive modeling because future information can cause temporal data leakage.

## Notebook Structure

The notebook contains code cells for:

- Importing libraries
- Loading the dataset
- Inspecting the dataset
- Cleaning data
- Checking missing values
- Validating the year column
- Sorting chronologically
- Creating yearly aggregates
- Creating moving averages
- Creating EWM features
- Creating rolling statistics
- Creating trend features
- Creating past-only features
- Merging temporal features
- Validating engineered features
- Visualizing temporal trends
- Correlation analysis
- Saving the final dataset
- Verifying the output

## Output

The notebook generates:

`Admission_Predict_Task2_Temporal_Features.csv`

The engineered dataset contains the original applicant information together with the newly created temporal features.

## Files

- `Task_2_Temporal_Feature_Engineering.ipynb` - Jupyter Notebook containing the complete implementation.
- `Admission_Predict_Task2_Temporal_Features.csv` - Dataset containing the engineered temporal features.

## Requirements

Install the required Python libraries if they are not already available:

```bash
pip install pandas numpy matplotlib seaborn
```

## Result

This task adds temporal context to the applicant data so that machine learning models can consider historical trends, recent performance, and performance stability rather than relying only on individual applicant values.
