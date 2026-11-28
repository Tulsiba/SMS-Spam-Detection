import streamlit as st
import joblib

# load trained ML model
model = joblib.load("spam_model.pkl")

#Page configuration
st.set_page_config(
    page_title= "SMS Spam Detector",
    page_icon= "📩",
    layout= "centered"

)

#custom design
st.markdown("""
<style>
.stAPP {
    background:
linear - gradient(135deg, #667eea, #764ba2);
}
.main-title{
    text- align: center;
    color : white;
    font- size : 38px;
    font- weight : bold;
}
.subtitle {
    text- align : center;
    color : white;
    font- size : 16px;
}
</style>
""", unsafe_allow_html= True)

#heading
st.markdown(
    '<p class= "main- title">📩SMS Spam Detector</p>',
    unsafe_allow_html= True
)

st.write("")

#Main application
st.markdown("### enter your message")

message = st.text_area(
    "Type your SMS below:",
    placeholder= "Example: Congratulations! You won a free prize. Click here!",
    height= 150
)

#buttons
col1 , col2 = st.columns(2)

with col1:
    classify  = st.button("🔍Classify Message",
    use_container_width= True)

with col2:
    clear = st.button("🗑️ clear", 
    use_container_width= True)

#classification
if classify:
    if message.strip() == "":
        st.warning("Please enter a message first!")

    else:
        predication = model.predict([message])

        if predication[0] == "spam":
            st.error ("⚠️ SPAM MESSAGE DETECTED!")
            st.write("This message may be unwanted or suspicious.")

        else:
            st.success("✅THIS IS NOT SPAM!")
            st.write("This message appears to be a normal SMS.")

#Sample messages

st.markdown("---")
st.markdown("###📝Try Sample Messages")

st.write("**Spam example:**")
st.code("Congratulations! You won a free prize. Call now!")

st.write("**Normal example:**")
st.code("Hey, are we meeting tomorrow at college?")

st.markdown("---")
st.caption("Powered by Python, Scikit- learn and Machine Learning")