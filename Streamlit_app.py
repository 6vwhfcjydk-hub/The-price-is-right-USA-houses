#Build streamlit app for my ML
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.title("Key in House values here")

with st.form("my_form"):
    st.write("Please enter the following values:")
    city = st.text_input("City")
    state = st.text_input("State")
    status = st.selectbox("Status", ["for_sale", "sold"])
    bedrooms = st.number_input("Number of Bedrooms", min_value=1.0, step=1.0)
    bathrooms = st.number_input("Number of Bathrooms", min_value=1.0, step=1.0)
    total_area_acres = st.number_input("Total Area in m²", min_value=0.0) / 4046.86  # Convert m² to acres
    House = st.number_input("Living Area Size in Sqft", min_value=100.0, step=1.0)
    Date = st.number_input("Date of Price Listing/Sale", min_value=2010.0, max_value=2026.0, step=0.1)
    submitted = st.form_submit_button("Submit")

if submitted:
    city=city.title()
    state=state.title()
    response = requests.post(f"{API_URL}/predict", json={"city": city,
                                                        "state": state,
                                                        "status": status,
                                                        "bed": bedrooms,
                                                        "bath": bathrooms,
                                                        "house_size": House,
                                                        "num_years": Date,
                                                        "acre_lot": total_area_acres})
    try:
        response.raise_for_status()
        prediction = response.json()["predicted_price"]
        st.success(f"The predicted house price is: ${float(prediction)}")
    except:
        st.error("Error occurred while making the prediction. Please try again.")