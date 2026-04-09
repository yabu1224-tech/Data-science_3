import pandas as pd

df_titanic = pd.read_csv(r'C:\Users\user\OneDrive\Desktop\assesment 3\train.csv')

print("--- First 5 Rows ---")
print(df_titanic.head())
print("\n--- DataFrame Info ---")
df_titanic.info()
print("\n--- Statistical Summary ---")
print(df_titanic.describe())
 
df_titanic['Age'] = df_titanic['Age'].fillna(df_titanic['Age'].median())
df_titanic['Embarked'] = df_titanic['Embarked'].fillna(df_titanic['Embarked'].mode()[0])
df_titanic.drop(columns=['Cabin'])
df_titanic.drop_duplicates()

print("--- Missing Values After Cleaning ---")
print(df_titanic.isnull().sum())

print("--- Survival Rate by Gender ---")
print(df_titanic.groupby('Sex')['Survived'].mean())

print("\n--- Survival Rate by Class ---")
print(df_titanic.groupby('Pclass')['Survived'].mean())

print("\n--- Average Age per Class ---")
print(df_titanic.groupby('Pclass')['Age'].mean())

age_gaps = [0, 12, 18, 60, 100]
labels = ['Child', 'Teenager', 'Adult', 'Senior']
df_titanic['Age_Group'] = pd.cut(df_titanic['Age'], bins=age_gaps, labels=labels)

print("\n--- Survival Rate by Age Group ---")
print(df_titanic.groupby('Age_Group')['Survived'].mean())
 
female_survivors = df_titanic[(df_titanic['Sex'] == 'female') & (df_titanic['Survived'] == 1)]
print(f"\nNumber of female survivors: {len(female_survivors)}")

children_survivors = df_titanic[(df_titanic['Age'] < 18) & (df_titanic['Survived'] == 1)]
print(f"Number of children survivors: {len(children_survivors)}")

first_class_high_prob = df_titanic[(df_titanic['Pclass'] == 1) & (df_titanic['Sex'] == 'female')]
print(f"Number of 1st class females: {len(first_class_high_prob)}")