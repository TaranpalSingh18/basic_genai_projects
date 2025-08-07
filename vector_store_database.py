from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

loader = TextLoader("SPEECH.txt", encoding="utf-8")
doc=loader.load()
text_splitter= CharacterTextSplitter(chunk_size=200, chunk_overlap=30)
docs = text_splitter.split_documents(doc)

embeddings = OllamaEmbeddings(model="gemma:2b")
db = FAISS.from_documents(docs, embeddings)
# print(db)

query="Yet, persistence without purpose can be like a ship sailing without a destination"
queries = db.similarity_search(query)
# print(queries[0].page_content)

#As A Retriver
retriver = db.as_retriever()
retriver.invoke(query)


db.save_local("vector_store_database.pkl")

