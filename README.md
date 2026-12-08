## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Encoding for the feature in the data set.

STEP 4:Apply Feature Transformation for the feature in the data set.

STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.

2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.

3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.

4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation

• Reciprocal Transformation

• Square Root Transformation

• Square Transformation

  # 2. POWER TRANSFORMATION
• Boxcox method

• Yeojohnson method

# CODING AND OUTPUT:
       # INCLUDE YOUR CODING AND OUTPUT SCREENSHOTS HERE
       
  ```
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv(r"C:\Users\acer\Downloads\titanic_dataset.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())

data['Age'] = data['Age'].fillna(data['Age'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])
data['Cabin'] = data['Cabin'].fillna('Unknown')

print("Missing values handled.")

sns.boxplot(x=data['Fare'])
plt.title("Boxplot - Fare")
plt.xlabel("Fare")
plt.show()

def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return df[(df[column] >= lower) & (df[column] <= upper)]

data = remove_outliers_iqr(data, 'Fare')
print("Outliers removed using IQR method.")

sns.countplot(x='Sex', data=data)
plt.title("Countplot - Gender Distribution")
plt.show()

sns.displot(data['Age'], kde=True)
plt.title("Displot - Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

crosstab_result = pd.crosstab(data['Sex'], data['Survived'])
print("\nCross Tabulation Result:")
print(crosstab_result)

correlation_matrix = data.select_dtypes(include=np.number).drop(
    columns=['PassengerId'], errors='ignore'
).corr()

sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# Step 8: Compare Skewness
print("\nSkewness Comparison:")
print(fare_data.skew())
```
<img width="1233" height="722" alt="Screenshot 2026-12-08 150337" src="https://github.com/user-attachments/assets/ccfbd3b6-980a-4a21-904d-88f28115763d" />

<img width="1101" height="733" alt="Screenshot 2026-12-08 150406" src="https://github.com/user-attachments/assets/e8263438-8b52-4d61-95f8-d03e2e735058" />

```

# FEATURE ENCODING - TITANIC DATASET

Step 1: Import Libraries
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Step 2: Load Dataset
data = sns.load_dataset('titanic')

# Rename sex column as gender
data.rename(columns={'sex': 'gender'}, inplace=True)

# Step 3: Create a Copy
encoded_data = data.copy()

# Step 4: Label Encoding
le = LabelEncoder()
encoded_data['gender_label'] = le.fit_transform(encoded_data['gender'])

# Step 5: Ordinal Encoding
oe = OrdinalEncoder(categories=[[1, 2, 3]])
encoded_data['pclass_ordinal'] = oe.fit_transform(encoded_data[['pclass']])

# Step 6: One-Hot Encoding
onehot = pd.get_dummies(encoded_data['embarked'], prefix='embarked', dtype=int)
encoded_data = pd.concat([encoded_data, onehot], axis=1)

# Step 7: Binary Encoding
gender_num = encoded_data['gender'].map({'female': 1, 'male': 2})
encoded_data['gender_binary'] = gender_num.apply(lambda x: format(x, '02b'))

# Step 8: Frequency Encoding
freq = encoded_data['embarked'].value_counts(normalize=True)
encoded_data['embarked_frequency'] = encoded_data['embarked'].map(freq)

# Step 9: Target Encoding
target = encoded_data.groupby('gender')['survived'].mean()
encoded_data['gender_target'] = encoded_data['gender'].map(target)

# Step 10: Count Encoding
count = encoded_data['embarked'].value_counts()
encoded_data['embarked_count'] = encoded_data['embarked'].map(count)

# Step 11: Display Results
print("\nOriginal and Encoded Features:")
print(encoded_data[
    ['gender', 'gender_label', 'gender_binary',
     'pclass', 'pclass_ordinal',
     'embarked', 'embarked_C', 'embarked_Q', 'embarked_S',
     'embarked_frequency', 'embarked_count', 'gender_target']
].head(10))

# Step 12: Save Dataset
encoded_data.to_csv('titanic_encoded.csv', index=False)

print("\nEncoded Dataset Saved Successfully!")

```
<img width="1141" height="672" alt="Screenshot 2026-12-08 151136" src="https://github.com/user-attachments/assets/dbbf4a81-7a0f-42ef-9b4a-48d541bfa351" />

# RESULT:
  Thus the Implementation of Feature Encoding and Feature Transformation executed successfully.


       
