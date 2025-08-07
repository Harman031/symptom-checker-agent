import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

# Disable TensorFlow usage in sentence-transformers
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["OPENAI_API_KEY"] = "your_api_key_here"  # Replace with your key

# Create embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# Sample dataset
dataset = [
    "Cramping",
    "Sharp, stabbing pain",
    "Bloating",
    "Nausea",
    "Vomiting",
    "Fever",
    "Loss of appetite",
    "Pain that comes and goes",
    "Pain that worsens with movement",
    "Pain with urination",
    "Yellowing of the skin (jaundice)",
    "When to seek immediate medical care: Severe pain, blood in stool, persistent vomiting, chest pain, yellow skin, swelling in abdomen.",
    "Common causes: Gas, indigestion, food poisoning, stomach virus, menstrual cramps, urinary tract infection, gallstones, appendicitis."
]

docs = [Document(page_content=text) for text in dataset]
vectorstore = Chroma.from_documents(docs, embedding_model, persist_directory="chroma_db")

# ✅ Fix: Prompt must include both `context` and `question`
prompt_template = """Use the following context to answer at the end . 
if you don't know answer, just say that i dont know, don't try to make an answer.
 
from langchain.prompts import  PromptTemplate
Context:
{context}

Question:
{question}

Answer:"""
PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 1}),
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": PROMPT,
        "document_variable_name": "context"  # 🔥 THIS LINE FIXES IT
    }
)
# FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/get_diagnosis")
async def get_diagnosis(request: Request):
    try:
        data = await request.json()
        symptom = data.get("symptom")

        if not symptom:
            return {"result": "No symptom provided."}

        diagnosis = qa_chain.run(symptom)
        return {"result": diagnosis}
    except Exception as e:
        return {"result": f"Error: {str(e)}"}