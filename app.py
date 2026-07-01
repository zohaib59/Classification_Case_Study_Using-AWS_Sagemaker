#You will just need to replace YOUR_AWS_ACCOUNT_ID 
and YourSageMakerExecutionRole with your actual AWS account details before running it


# Import Required Libraries
import boto3
import sagemaker
import pandas as pd
import numpy as np
from sagemaker.inputs import TrainingInput
from sagemaker.estimator import Estimator
from sagemaker.serializers import CSVSerializer # Required for endpoint prediction
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Initialize SageMaker session
session = sagemaker.Session()

# -------------------------------------------------------------------
# HARDCODE YOUR IAM ROLE HERE
# Replace with your actual AWS Account ID and SageMaker Role Name
# -------------------------------------------------------------------
role = "arn:aws:iam::YOUR_AWS_ACCOUNT_ID:role/YourSageMakerExecutionRole"
region = boto3.Session().region_name

# Use SageMaker's default bucket to avoid name collisions and creation errors
bucket_name = session.default_bucket() 
print(f"Using S3 bucket: {bucket_name}")
s3 = boto3.client("s3")

# Step 2: Load Dataset Locally
data_path = r"C:\Users\zohaib khan\OneDrive\Desktop\USE ME\dump\zk\ASW_ML"
train_data = pd.read_csv(f"{data_path}/churn_training.csv")
test_data = pd.read_csv(f"{data_path}/churn_testing.csv")

# Step 3: Data Preprocessing
# Apply mean imputation ONLY to numeric columns to prevent Pandas errors
numeric_cols = train_data.select_dtypes(include=np.number).columns
train_data[numeric_cols] = train_data[numeric_cols].fillna(train_data[numeric_cols].mean())
test_data[numeric_cols] = test_data[numeric_cols].fillna(test_data[numeric_cols].mean())

# Create a new LabelEncoder for EACH column to prevent overriding mapping
for col in ["Gender", "Subscription Type", "Churn"]:
    encoder = LabelEncoder() 
    train_data[col] = encoder.fit_transform(train_data[col].astype(str))
    
    # Handle unseen labels in test data safely
    test_data[col] = test_data[col].astype(str).map(lambda s: s if s in encoder.classes_ else '<unknown>')
    encoder.classes_ = np.append(encoder.classes_, '<unknown>')
    test_data[col] = encoder.transform(test_data[col])

train_data.drop_duplicates(inplace=True)

X = train_data.drop(columns=["Churn", "CustomerID"])
y = train_data["Churn"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
test_data_scaled = scaler.transform(test_data.drop(columns=["Churn", "CustomerID"]))

# XGBoost requires the target variable (y) to be the FIRST column
train_final = pd.concat([y_train.reset_index(drop=True), pd.DataFrame(X_train_scaled)], axis=1)
val_final = pd.concat([y_val.reset_index(drop=True), pd.DataFrame(X_val_scaled)], axis=1)

# XGBoost requires NO Headers and NO Index in the CSV
train_final.to_csv("train.csv", index=False, header=False)
val_final.to_csv("val.csv", index=False, header=False)

# Step 4: Upload Data to S3
s3.upload_file("train.csv", bucket_name, "data/train.csv")
s3.upload_file("val.csv", bucket_name, "data/val.csv")
print("Datasets uploaded to S3.")

# Step 5: Define SageMaker Estimator (XGBoost Algorithm)
xgboost_container = sagemaker.image_uris.retrieve("xgboost", region, "1.5-1")
estimator = Estimator(
    xgboost_container,
    role,
    instance_count=1,
    instance_type="ml.m5.large", # Safer instance type for modern SageMaker training
    output_path=f"s3://{bucket_name}/output",
    sagemaker_session=session,
)
estimator.set_hyperparameters(objective="binary:logistic", num_round=100)

# Step 6: Train Model
train_input = TrainingInput(s3_data=f"s3://{bucket_name}/data/train.csv", content_type="csv")
val_input = TrainingInput(s3_data=f"s3://{bucket_name}/data/val.csv", content_type="csv")
estimator.fit({"train": train_input, "validation": val_input})
print("Model training complete.")

# Step 7: Deploy Model
predictor = estimator.deploy(
    initial_instance_count=1,
    instance_type="ml.t2.medium",
)

# Tell the endpoint to expect CSV-formatted data (since we are passing a Numpy array)
predictor.serializer = CSVSerializer() 
print("Model deployed successfully.")

# Step 8: Test Deployed Model
predictions = predictor.predict(test_data_scaled)
print("Predictions: ", predictions)

# Step 9: Cleanup Resources
predictor.delete_endpoint()
print("Endpoint deleted.")

# Clean up the specific files we uploaded to the default bucket
try:
    s3.delete_object(Bucket=bucket_name, Key="data/train.csv")
    s3.delete_object(Bucket=bucket_name, Key="data/val.csv")
    print("S3 files deleted.")
except Exception as e:
    print(f"Cleanup failed: {e}")
