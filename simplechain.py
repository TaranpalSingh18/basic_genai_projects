from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

llm = ChatOllama(model="gemma:2b")

prompt = PromptTemplate(
template='Give me 5 ideas about the following : {topic}',
input_variables=['topic']
)
parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({'topic': 'How to learn OpenCV'})

print(chain.get_graph().print_ascii())

