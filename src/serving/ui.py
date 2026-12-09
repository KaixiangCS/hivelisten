import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="HiveListen")
st.title("HiveListen")
st.write("Upload a recording from inside a hive, at least 60 seconds long. "
         "The model listens to the first 60 seconds and says if the queen seems to be there.")

try:
    health_response = requests.get(API_URL + "/health", timeout=60)
    health_response.raise_for_status()
    health = health_response.json()
    if health.get("status") != "ok" or not health.get("model_version"):
        raise ValueError("Invalid health response")
except (requests.RequestException, ValueError):
    st.error("The backend is not reachable at " + API_URL + ". Start it with: make serve")
    st.stop()
st.caption("Model version " + health["model_version"])

file = st.file_uploader("Hive recording", type=["wav", "flac", "ogg", "mp3"])
if file is not None and st.button("Check this recording"):
    st.session_state.pop("answer", None)
    if file.size > 200 * 1024 * 1024:
        st.error("Recording exceeds the 200 MiB upload limit.")
    else:
        try:
            with st.spinner("Listening..."):
                response = requests.post(API_URL + "/predict", files={"file": (file.name, file.getvalue())},
                                         timeout=300)
            body = response.json()
            if not isinstance(body, dict):
                raise TypeError("Invalid prediction response")
            st.session_state["answer"] = (file.name, response.status_code, body)
        except (requests.RequestException, TypeError, ValueError):
            st.error("The prediction service did not return a valid response. Please try again.")

if "answer" in st.session_state:
    name, status, body = st.session_state["answer"]
    st.subheader(name)
    if status != 200:
        st.error(str(body.get("detail", "Prediction failed. Please try again.")))
    else:
        if body["prediction"] == "queen absent":
            st.warning("Queen absent. This hive is worth a closer look.")
        else:
            st.success("Queen present.")
        st.metric("Score for queen absent (the line is at 0.5)", body["score"])
        for flag in body["quality_flags"]:
            st.warning("Quality flag: " + flag.replace("_", " ") + ". The answer may not be reliable. Please record again.")
        st.caption("The beekeeper confirms the queen's state by inspecting the hive. This is only a first check.")
        with st.expander("Details"):
            st.json(body)
