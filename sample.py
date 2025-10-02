import streamlit as st
import os
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SimpleSequentialChain, SequentialChain

# Page config
st.set_page_config(
    page_title="IONNOVA LLC – LangChain Chains",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Amazon-style branding
st.markdown("""
    <style>
        .main {
            padding-left: 5%;
            padding-right: 5%;
        }
        h1, h2, h3 {
            color: #232f3e;
        }
        .stApp {
            font-family: 'Segoe UI', sans-serif;
        }
        .highlight {
            background-color: #ff9900;
            padding: 0.2em 0.4em;
            border-radius: 4px;
            color: white;
            font-weight: bold;
        }
        .codeblock {
            background-color: #232f3e;
            color: #ffffff;
            padding: 1em;
            border-radius: 6px;
            font-size: 0.9em;
        }
    </style>
""", unsafe_allow_html=True)

# Branding
st.title("💼 IONNOVA LLC")
st.markdown('<h2 class="highlight">2.2: Building and Composing Chains</h2>', unsafe_allow_html=True)

# API Key Input
api_key = st.text_input("🔐 Enter your OpenAI API key", type="password")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key
    llm = ChatOpenAI(model="gpt-4", temperature=0)

    # Section 1
    st.subheader("🔗 The Role of Chains in LangChain")
    st.markdown("""
    Chains in LangChain serve as the fundamental orchestration mechanism for guiding language model behavior through structured, multi-step tasks.

    Unlike agents, which determine the control flow at runtime, chains are deterministic pipelines where each step is predefined and executed in sequence.

    Chains are ideal for:
    - Controlled reasoning
    - Sequential formatting
    - Repeated logic application (e.g., summarization, formatting, transformation)
    """)

    # Section 2
    st.subheader("🧬 Chain Variants in LangChain")
    st.markdown("""
    - **LLMChain**: A basic chain that pairs a single prompt with a language model.
    - **SimpleSequentialChain**: A linear chain where each output feeds into the next.
    - **SequentialChain**: Advanced chaining with named inputs/outputs and intermediate variables.
    """)

    # Section 3
    st.subheader("🧠 Creating an LLMChain for Question Answering")
    topic = st.text_input("Enter a topic for Q&A:")
    if topic:
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="What are the latest trends in {topic}?"
        )
        chain = LLMChain(llm=llm, prompt=prompt)
        response = chain.run({"topic": topic})
        st.markdown('<div class="codeblock">', unsafe_allow_html=True)
        st.code(response)
        st.markdown('</div>', unsafe_allow_html=True)

    # Section 4
    st.subheader("🔁 Composing Multi-Step Logic with SimpleSequentialChain")
    input_text = st.text_area("Paste content to summarize and rephrase:")
    if st.button("Run SimpleSequentialChain"):
        summarize_prompt = PromptTemplate(
            input_variables=["input_text"],
            template="Summarize this content: {input_text}"
        )
        summarize_chain = LLMChain(llm=llm, prompt=summarize_prompt)

        rephrase_prompt = PromptTemplate(
            input_variables=["text"],
            template="Rephrase this summary professionally: {text}"
        )
        rephrase_chain = LLMChain(llm=llm, prompt=rephrase_prompt)

        pipeline = SimpleSequentialChain(chains=[summarize_chain, rephrase_chain], verbose=True)
        output = pipeline.run(input_text)
        st.markdown('<div class="codeblock">', unsafe_allow_html=True)
        st.code(output)
        st.markdown('</div>', unsafe_allow_html=True)

    # Section 5
    st.subheader("🧠 Advanced Composition with SequentialChain")
    entity_input = st.text_area("Paste content to extract entities and format:")
    if st.button("Run SequentialChain"):
        entity_prompt = PromptTemplate(
            input_variables=["input_text"],
            template="Extract all people, organizations, and locations from the following: {input_text}"
        )
        entity_chain = LLMChain(llm=llm, prompt=entity_prompt, output_key="entities")

        summary_prompt = PromptTemplate(
            input_variables=["entities"],
            template="Summarize the following extracted entities: {entities}"
        )
        summary_chain = LLMChain(llm=llm, prompt=summary_prompt, output_key="summary")

        format_prompt = PromptTemplate(
            input_variables=["summary"],
            template="Format this into a user-friendly paragraph: {summary}"
        )
        format_chain = LLMChain(llm=llm, prompt=format_prompt, output_key="final_output")

        sequential_chain = SequentialChain(
            chains=[entity_chain, summary_chain, format_chain],
            input_variables=["input_text"],
            output_variables=["final_output"],
            verbose=True
        )

        result = sequential_chain({"input_text": entity_input})
        st.markdown('<div class="codeblock">', unsafe_allow_html=True)
        st.code(result["final_output"])
        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.warning("Please enter your OpenAI API key to activate the chains.")

