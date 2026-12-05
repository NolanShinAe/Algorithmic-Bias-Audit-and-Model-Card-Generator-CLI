#Importing pandas library and display function
import pandas as pd
from IPython.display import display

#Loading data into a DataFrame
df = pd.read_csv('raw/genz_college_admission_prediction.csv')


#Inspecting the data
print("Inspecting Data:")
display(df.head())
display(df.tail())
df.info()


#Selecting chosen demographics
selected_df = df[[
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
]]

# #Inspecting selected data
print("\n\n\nInspecting Selected Data:")
display(selected_df.head())
display(selected_df.tail())
selected_df.info()

#Saving selected data into the processed folder
selected_df.to_csv('processed/admission_selected.csv', index=False)



#Checking for null and duplicated rows
print("Checking for null and duplicated rows:")
display(selected_df.isnull().sum())
print("Duplicated rows:", selected_df.duplicated().sum())

#Removing null entries
cleaned_df = selected_df.dropna().copy()

#Inspecting cleaned data
print("\n\n\nInspecting Cleaned Data:")
display(cleaned_df.head())
display(cleaned_df.tail())
cleaned_df.info()

#Saving cleaned data into the processed folder
cleaned_df.to_csv('processed/admission_cleaned.csv', index=False)


#Separating the student ids
student_ids = cleaned_df['student_id']
student_ids.to_csv('processed/admission_ids.csv', index=False)


#Separating the protected attributes
protected_df = cleaned_df[['gender', 'state', 'age', 'family_income']]
protected_df.to_csv('processed/admission_protected.csv', index=False)

#Separating predictive attributes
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
predictive_df.to_csv('processed/admission_predictive.csv', index=False)


#Separating the actual outcomes
outcomes_df = cleaned_df[['admission_status']]
outcomes_df.to_csv('processed/admission_outcomes.csv', index=False)