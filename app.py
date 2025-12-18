import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


df=pd.read_csv("data/resumes.csv")

le_edu=LabelEncoder()
le_gender=LabelEncoder()
df['education_level']=le_edu.fit_transform(df['education_level'])
df['gender']=le_gender.fit_transform(df['gender'])

x = df.select_dtypes(include=['number']).drop(columns=['shortlisted'])
y = df['shortlisted']

x_train,x_test,y_train,y_test=train_test_split(x ,y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
print("ACCURACY: ",accuracy_score(y_test,y_pred))
("Gender distribution: ")
print("\n--- Fairness Check ---")

print("Gender distribution:")
print(df['gender'].value_counts())

gender_map = {i: label for i, label in enumerate(le_gender.classes_)}

fairness = df.groupby('gender')['shortlisted'].mean().rename(index=gender_map)
print("\nSelection rate by gender:")
print(fairness)

feature_names=x.columns
coefficients= model.coef_[0]

importance= pd.DataFrame({'Features': feature_names, 'Importance': coefficients}).sort_values(by='Importance',ascending=False)

print("\n---Features Importance---")
print(importance)

print("\n===Resume scoring system===")
exp= float(input("years of experience: "))
skill=float(input("skills match score(0-100): "))
edu=input("Education(Bachelor, Master ,PhD): ").strip().capitalize()
gender_input=input("gender(Male/Female): ").strip().capitalize()
if edu not in le_edu.classes_:
    print(f"Invalid education value. choose from {list(le.edu.classes_)}")
    exit()
if gender_input not in le_gender.classes_:
    print(f"Invalid gender value. choose from {list(le.gender.classes_)}")
    exit()
edu_enc=le_edu.transform([edu])[0]
gender_enc=le_gender.transform([gender_input])[0]
sample=pd.DataFrame([[exp,skill,edu_enc,gender_enc]],columns=x.columns)
prob= model.predict_proba(sample)[0][1]
print(f"\nShortlisted Probability: {prob:.2f}")
if prob >= 0.6:
    print("candidate likely to be SHORTLISTED")
else:
    print("candidate likely to be REJECTED")