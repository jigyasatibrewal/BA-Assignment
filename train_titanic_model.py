import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("🚢 Titanic Model Training Script")
print("=" * 50)

# Load the Titanic dataset
# Download from: https://www.kaggle.com/c/titanic/data
train = pd.read_csv('train.csv')

print(f"\n✅ Dataset loaded: {train.shape[0]} rows, {train.shape[1]} columns")

# Preprocess the data
print("\n🔧 Preprocessing data...")

# Convert categorical variables to numeric
train['Sex'] = train['Sex'].map({'male': 1, 'female': 0})
train['Embarked'] = train['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# Fill missing values
train['Age'].fillna(train['Age'].median(), inplace=True)
train['Fare'].fillna(train['Fare'].median(), inplace=True)
train['Embarked'].fillna(0, inplace=True)

print("   ✓ Converted Sex to numeric (0=Female, 1=Male)")
print("   ✓ Converted Embarked to numeric (0=S, 1=C, 2=Q)")
print("   ✓ Filled missing Age and Fare values")

# Select features for the model
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X = train[features]
y = train['Survived']

print(f"\n📊 Features used: {features}")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n📈 Training set: {X_train.shape[0]} samples")
print(f"📉 Testing set: {X_test.shape[0]} samples")

# Train the Decision Tree model
print("\n🤖 Training Decision Tree model...")
model = DecisionTreeClassifier(max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("   ✓ Model trained successfully!")

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Model Accuracy: {accuracy:.2%}")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived']))

# Save the model
model_filename = 'titanic_model.pkl'
joblib.dump(model, model_filename)
print(f"\n💾 Model saved as: {model_filename}")

print("\n" + "=" * 50)
print("✅ Training complete! You can now use the Streamlit app.")
print("\nTo run the app:")
print("  streamlit run titanic_prediction_app.py")
