import os
from dotenv import load_dotenv
load_dotenv()

os.environ['LANGCHAIN_API_KEY']=os.getenv('LANGCHAIN_API_KEY')
os.environ['LANGCHAIN_TRACING_V2']="true"
os.environ['LANGCHAIN_PROJECT']=os.getenv('LANGCHAIN_PROJECT')

from langchain_ollama import OllamaLLM
#added the model
from langchain_core.prompts import PromptTemplate
#added the prompt temp
from langchain_core.output_parsers import StrOutputParser
#added the output parser
import streamlit as st
#added streamlit 

prompt = PromptTemplate(
    template = "You are Ollama Best Model, so give answers for the following questions: {questions}",
    input_variables=['questions']
)

model = OllamaLLM(model="gemma:2b")

st.title("Langchain using Google Gemma: 2b model")
input_text= st.text_input("What's on your mind?")

output_parser = StrOutputParser()
chain = prompt | model | output_parser
result = chain.invoke({'questions': input_text})

st.write(result)









