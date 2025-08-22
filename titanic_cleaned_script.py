import pandas as pd
import numpy as np

df = pd.read_csv("titanic.csv")

print("First 5 rows:")
print(df.head())

print("\nShape of dataset:", df.shape)
print("\nColumn names:", df.columns.tolist())

print("\nMissing values per column:")
print(df.isnull().sum())

df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.')
df['IsMinor'] = np.where(df['Age'] < 18, 1, 0)

avg_fare_survived = df.groupby('Survived')['Fare'].mean().to_dict()
std_age = np.std(df['Age'])
age_20_40_count = np.sum((df['Age'] >= 20) & (df['Age'] <= 40))

print("\nAverage Fare by Survival:", avg_fare_survived)
print("Std Dev of Age:", std_age)
print("Passengers aged 20-40:", age_20_40_count)

survival_by_class = df.groupby('Pclass')['Survived'].mean()
print("\nAverage Survival Rate by Pclass:\n", survival_by_class)

top_3_fares = df[['Name', 'Fare']].sort_values(by='Fare', ascending=False).head(3)
print("\nTop 3 passengers with highest fares:\n", top_3_fares)

df.to_csv("titanic_cleaned.csv", index=False)
print("\n Cleaned Titanic dataset saved as titanic_cleaned.csv")
