import pandas as pd
import random

data = []

skills = ["python", "sql", "machine learning", "excel", "data analysis"]

for _ in range(1000):
    exp = random.randint(0, 10)
    skill_score = random.randint(40, 100)
    edu = random.choice(["Bachelors", "Masters", "PhD"])
    gender = random.choice(["Male", "Female"])

    resume = f"Experienced in {random.choice(skills)} and {random.choice(skills)}"

    shortlisted = 1 if (skill_score > 70 and exp > 2) else 0

    data.append([resume, exp, skill_score, edu, gender, shortlisted])

df = pd.DataFrame(data, columns=[
    "resume_text",
    "years_experience",
    "skills_match_score",
    "education_level",
    "gender",
    "shortlisted"
])

df.to_csv("data/resumes.csv", index=False)
print("Dataset created!")
