import streamlit as st
from rag_pipeline import ask_question

st.set_page_config(

    page_title = "AI PDF RAG ASSISTANT",
    page_icon = "📚",
    layout = "wide"
)

st.title("📚 AI PDF RAG ASISTANT")
st.write("Ask questions about indexed PDF ")

question = st.text_area(

    "Enter Your Question",
    placeholder="Type Question Here"


)

if st.button("Ask Question", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")
    else:

        try:

            with st.spinner("Searching PDF and generating answer..."):
                answer = ask_question(question)

            st.subheader("Answer")
            st.write(answer)

        except Exception as error:

            st.error(f"Something went worng:  {error}")
                
