import streamlit as st
import pandas as pd
import joblib

# Load the pre-trained model
filename = 'titanic_model.pkl'
loaded_model = joblib.load(open(filename, 'rb'))

# Define the correct column names for Titanic dataset
columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

# Define the prediction function
def predict_survival(features):
    """
    Predicts whether a passenger survived the Titanic disaster.
    Returns: 0 (Did not survive) or 1 (Survived)
    """
    prediction = loaded_model.predict(features)
    return prediction

# Create the Streamlit app
st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival probability")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    # Passenger Class
    Pclass = st.selectbox(
        "Passenger Class",
        options=[1, 2, 3],
        format_func=lambda x: f"Class {x} ({'Upper' if x==1 else 'Middle' if x==2 else 'Lower'})"
    )

    # Sex
    Sex = st.selectbox(
        "Gender",
        options=[0, 1],
        format_func=lambda x: "Male" if x == 1 else "Female"
    )

    # Age
    Age = st.slider("Age", min_value=0, max_value=80, value=30)

    # SibSp (number of siblings/spouses aboard)
    SibSp = st.number_input(
        "Number of Siblings/Spouses Aboard",
        min_value=0,
        max_value=8,
        value=0
    )

with col2:
    # Parch (number of parents/children aboard)
    Parch = st.number_input(
        "Number of Parents/Children Aboard",
        min_value=0,
        max_value=6,
        value=0
    )

    # Fare
    Fare = st.number_input(
        "Ticket Fare (in pounds)",
        min_value=0.0,
        max_value=600.0,
        value=50.0,
        step=1.0
    )

    # Embarked (port of embarkation)
    Embarked = st.selectbox(
        "Port of Embarkation",
        options=[0, 1, 2],
        format_func=lambda x: "Southampton" if x == 0 else "Cherbourg" if x == 1 else "Queenstown"
    )

# Create a dataframe with the user input
input_data = pd.DataFrame([[Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]], 
                          columns=columns)

# Display the input data
st.subheader("Input Summary")
st.dataframe(input_data)

# Make a prediction
if st.button("🔮 Predict Survival", type="primary"):
    prediction = predict_survival(input_data)
    probability = loaded_model.predict_proba(input_data)[0]

    st.divider()

    if prediction[0] == 1:
        st.success("✅ **Prediction: SURVIVED**")
        st.write(f"**Survival Probability:** {probability[1]:.2%}")
    else:
        st.error("❌ **Prediction: DID NOT SURVIVE**")
        st.write(f"**Survival Probability:** {probability[1]:.2%}")

    # Show probability breakdown
    st.write("---")
    st.write("**Probability Breakdown:**")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Did Not Survive", f"{probability[0]:.2%}")
    with col2:
        st.metric("Survived", f"{probability[1]:.2%}")
