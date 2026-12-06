#Importing pandas library and display function
import os
import pandas as pd
from IPython.display import display



#Creating the processed folder if it doesn't exist
os.makedirs('processed', exist_ok=True)


#Loading data into a DataFrame
try:
    df = pd.read_csv('raw/genz_college_admission_prediction.csv')
    print("Dataset loaded successfully!")

except FileNotFoundError:
    raise FileNotFoundError("Error: Raw dataset file not found.")

except pd.errors.EmptyDataError:
    raise ValueError("Error: Raw dataset file is empty.")

except pd.errors.ParserError:
    raise ValueError("Error: Unable to parse the CSV file.")

#Inspecting the data
print("Inspecting Data:")
display(df.head())
display(df.tail())
df.info()



#Selecting chosen demographics
expected_columns = [
    'student_id',

    #protected attributes
    'age',
    'gender',
    'state',
    'family_income',

    #predictive attributes
    'high_school_gpa',
    'sat_score',
    'act_score',
    'attendance_rate',
    'ap_courses',
    'extracurricular_count',
    'volunteer_hours',
    'leadership_positions',
    'coding_projects',
    'online_certifications',
    'essay_score',
    'recommendation_score',
    'interview_score',

    #actual outcome
    'admission_status'
]

#Checking whether required columns exist
missing_columns = [
    col for col in expected_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

selected_df = df[expected_columns].copy()

# #Inspecting selected data
print("\n\n\nInspecting Selected Data:")
display(selected_df.head())
display(selected_df.tail())
selected_df.info()

#Saving selected data into the processed folder
try:
    selected_df.to_csv('processed/admission_selected.csv', index=False)
    print("\nSelected dataset saved successfully!")

except OSError as e:
    print(f"Error saving selected dataset: {e}")



#Checking for null and duplicated rows
print("\n\n\nChecking for null and duplicated rows:")
display(selected_df.isnull().sum())
print("Duplicated rows:", selected_df.duplicated().sum())

#Removing null entries
cleaned_df = selected_df.dropna().copy()

#Inspecting cleaned data
print("\nInspecting Cleaned Data:")
display(cleaned_df.head())
display(cleaned_df.tail())
cleaned_df.info()

#Saving cleaned data into the processed folder
try:
    cleaned_df.to_csv('processed/admission_cleaned.csv', index=False)
    print("\nCleaned dataset saved successfully!")

except OSError as e:
    print(f"Error saving cleaned dataset: {e}")



#Separating the student ids, protected attributes, predictive attributes, and outcomes
student_ids = cleaned_df['student_id']
protected_df = cleaned_df[['gender', 'state', 'age', 'family_income']]
predictive_df = cleaned_df[[
    'high_school_gpa',
    'sat_score',
    'act_score',
    'attendance_rate',
    'ap_courses',
    'extracurricular_count',
    'volunteer_hours',
    'leadership_positions',
    'coding_projects',
    'online_certifications',
    'essay_score',
    'recommendation_score',
    'interview_score']]
outcomes_df = cleaned_df[['admission_status']]

#Saving the separated datasets
try:
    student_ids.to_csv('processed/admission_ids.csv', index=False)
    protected_df.to_csv('processed/admission_protected.csv', index=False)
    predictive_df.to_csv('processed/admission_predictive.csv', index=False)
    outcomes_df.to_csv('processed/admission_outcomes.csv', index=False)

    print("All separated datasets saved successfully!")

except OSError as e:
    print(f"Error saving separated datasets: {e}")