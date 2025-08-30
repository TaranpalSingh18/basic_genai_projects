import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains.llm_math.base import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from langchain.callbacks import StreamingStdOutCallbackHandler

# -------------------------------
# Streamlit UI setup
# -------------------------------
st.set_page_config(page_title="Text to Math Problem Solver and Data Search Assistant")
st.title("Text to Math Problem Solver using Google Gemma 2")

groq_api_key = st.sidebar.text_input(type="password", label="Groq API Key")

if not groq_api_key:
    st.info("Please provide the groq api key to continue")
    st.stop()

# -------------------------------
# LLM setup
# -------------------------------
llm = ChatGroq(model="Gemma2-9b-It", api_key=groq_api_key)

# -------------------------------
# Tools
# -------------------------------
# Wikipedia tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the internet and solving your math problem"
)

# Math chain tool
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="LLM Math Chain",
    func=math_chain.run,
    description="This is a math chain tool. Only input the mathematical expression, nothing else"
)

# Reasoning tool with a custom prompt
prompt = """
You are an agent for solving user queries which are mainly 
mathematical questions. Logically arrive at 
the solution and provide the detailed explanation and display 
it pointwise for the question below.
Question: {question}
Answer: 
"""
prompt_temp = PromptTemplate(template=prompt, input_variables=["question"])
chain = LLMChain(llm=llm, prompt=prompt_temp)

reasoning_tool = Tool(
    name="Reasoning Tool",
    func=chain.run,
    description="This tool is used for combining the LLM and the prompt"
)


assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! I am a Math Chatbot who can answer all your queries."}
    ]

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

question = st.text_area("Enter the question:", "I have 5 balls, 10 bats and 10 wickets, calculate the sum")

if st.button("Find my answer"):
    if question:
        with st.spinner("Generating Response..."):
            st.session_state["messages"].append({"role": "user", "content": question})
            st.chat_message("user").write(question)

 
            st_cb = StreamingStdOutCallbackHandler()
            response = assistant_agent.run(question, callbacks=[st_cb])
            st.session_state["messages"].append({"role": "assistant", "content": response})
            st.chat_message("assistant").write(response)

            st.write("### Response:")
            st.success(response)

    else:
        st.warning("Please enter a question!")
