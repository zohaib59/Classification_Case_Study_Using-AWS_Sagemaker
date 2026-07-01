Classification_Case_Study_Using-AWS_Sagemaker
# 🚀 AWS SageMaker End-to-End Classification Pipeline

A lightweight, fully functional Python script to train and deploy an XGBoost classification model using AWS SageMaker and Boto3. This pipeline takes you from raw local data to a live cloud prediction endpoint, completely handling data formatting, model hosting, and cost-saving cleanup.I just built a clean, end-to-end XGBoost classification pipeline that goes from raw CSVs to a live prediction endpoint in under 100 lines of Python. No heavy frameworks, no bloated code—just straightforward AWS integration.
Deploying an ML model on AWS SageMaker shouldn't require a Ph.D. in cloud engineering. ☁️🚀

## 📋 Features

* **Automated S3 Management:** Automatically uses SageMaker's default buckets to prevent naming collisions.
* **Robust Preprocessing:** Handles missing values, scales numerical features, and applies safe label encoding for categorical text.
* **XGBoost Compliant:** Formats data precisely to AWS XGBoost standards (no headers, no indices, target variable first).
* **Cost-Conscious:** Automatically tears down the endpoint and cleans up S3 storage immediately after testing.
Hook: Start with a bold, relatable statement to stop the scroll.

## 🛠 Prerequisites

Before running the script, ensure you have the following configured:
* **AWS Account & IAM Role:** An IAM role with `AmazonSageMakerFullAccess` and `AmazonS3FullAccess` permissions.
* **Python Packages:** `boto3`, `sagemaker`, `pandas`, `numpy`, `scikit-learn`
* **AWS CLI:** Authenticated locally with your AWS credentials.

## ⚙️ Step-by-Step Pipeline Flow

**1. Authentication & Boto3 Setup**
Initializes the SageMaker session and defines the hardcoded IAM role for cloud execution.

**2. Local Data Loading**
Reads the raw `churn_training.csv` and `churn_testing.csv` datasets.

**3. Data Preprocessing**
Imputes numerical means, encodes text safely (accounting for unseen labels), scales features via `StandardScaler`, and formats the dataframe.

**4. S3 Dataset Upload**
Uploads the processed, headerless CSVs securely to the SageMaker default S3 bucket.

**5. Model Training**
Configures the AWS built-in XGBoost container and launches a training job on an `ml.m5.large` instance.

**6. Model Deployment**
Deploys the trained artifact to a live `ml.t2.medium` endpoint equipped with a `CSVSerializer`.

**7. Testing the Deployed Model**
Passes the scaled test dataset to the live endpoint to retrieve and print live predictions.

**8. Resource Cleanup**
Deletes the live endpoint and removes the generated CSVs from S3 to prevent ongoing AWS charges.

#AWS #MachineLearning #DataScience #SageMaker #CloudComputing #Python #MLOps #Boto3


   `role = "arn:aws:iam::YOUR_AWS_ACCOUNT_ID:role/YourSageMakerExecutionRole"`
3. Update the `data_path` to point to your local dataset folder.
4. Run the script: `python sagemaker_pipeline.py`
