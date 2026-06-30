import streamlit as st
import pickle
import pandas as pd

# ---------------------------
# Streamlit Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="✋",
    layout="centered"
)

st.title("✋ Hand Gesture Recognition")
st.write("Enter the hand landmark values to predict the gesture.")

# ---------------------------
# Load Model
# ---------------------------
try:
    with open("gesture_model.pkl", "rb") as file:
        model = pickle.load(file)
    st.success("✅ Model loaded successfully!")
except FileNotFoundError:
    st.error("❌ gesture_model.pkl file not found.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# ---------------------------
# Input Fields
# ---------------------------
thumb_x = st.number_input("Thumb X", value=0.0)
thumb_y = st.number_input("Thumb Y", value=0.0)

index_x = st.number_input("Index X", value=0.0)
index_y = st.number_input("Index Y", value=0.0)

middle_x = st.number_input("Middle X", value=0.0)
middle_y = st.number_input("Middle Y", value=0.0)

ring_x = st.number_input("Ring X", value=0.0)
ring_y = st.number_input("Ring Y", value=0.0)

pinky_x = st.number_input("Pinky X", value=0.0)
pinky_y = st.number_input("Pinky Y", value=0.0)

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Gesture"):

    input_data = pd.DataFrame(
        [[
            thumb_x,
            thumb_y,
            index_x,
            index_y,
            middle_x,
            middle_y,
            ring_x,
            ring_y,
            pinky_x,
            pinky_y
        ]],
        columns=[
            "thumb_x",
            "thumb_y",
            "index_x",
            "index_y",
            "middle_x",
            "middle_y",
            "ring_x",
            "ring_y",
            "pinky_x",
            "pinky_y"
        ]
    )

    st.subheader("Input Values")
    st.dataframe(input_data)

    try:
        prediction = model.predict(input_data)

        st.success("✅ Prediction Successful!")
        st.write("### Predicted Gesture")
        st.info(prediction[0])

    except Exception as e:
        st.error(f"❌ Prediction Error: {e}")