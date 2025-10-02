import streamlit as st

st.set_page_config(page_title="IONNOVA LLC – LangChain Chains", layout="wide")

st.title("IONNOVA LLC")
st.header("2.2: Building and Composing Chains")

st.subheader("🔗 The Role of Chains in LangChain")
st.markdown("""
Chains in LangChain serve as the fundamental orchestration mechanism for guiding language model behavior through structured, multi-step tasks.

Unlike agents, which determine the control flow at runtime, chains are deterministic pipelines where each step is predefined and executed in sequence.

Chains are ideal for:
- Controlled reasoning
- Sequential formatting
- Repeated logic application (e.g., summarization, formatting, transformation)
""")

st.subheader("🧬 Chain Variants in LangChain")
st.markdown("""
- **LLMChain**: A basic chain that pairs a single prompt with a language model.
- **SimpleSequentialChain**: A linear chain where each output feeds into the next.
- **SequentialChain**: Advanced chaining with named inputs/outputs and intermediate variables.
""")

st.subheader("🧠 Creating an LLMChain for Question Answering")
st.code("""
llm = ChatOpenAI(model="gpt-4", temperature=0)

prompt = PromptTemplate(
    input_variables=["topic"],
    template="What are the latest trends in {topic}?"
)

chain = LLMChain(llm=llm, prompt=prompt)
response = chain.run({"topic": "machine learning"})
print(response)
""", language="python")

st.markdown("This encapsulates a full round-trip generation using a dynamic prompt.")

st.subheader("🔁 Composing Multi-Step Logic with SimpleSequentialChain")
st.markdown("Example: Summarize → Rephrase")

st.code("""
from langchain.chains import SimpleSequentialChain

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

output = pipeline.run("The global AI market is projected to grow significantly over the next decade.")
print(output)
""", language="python")

st.subheader("🧠 Advanced Composition with SequentialChain")
st.markdown("Use Case: Extract Entities → Summarize → Format Response")

st.code("""
from langchain.chains import SequentialChain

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

result = sequential_chain({"input_text": "OpenAI and Google DeepMind are competing in developing AGI."})
print(result["final_output"])
""", language="python")

st.markdown("This modular design enables debugging, logging, and reusability.")



