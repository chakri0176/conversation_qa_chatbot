import streamlit as st
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os
load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
st.title("Conversation Q&A chatbot along with pdf chat history.")
st.write("Upload pdf's and chat with their content!")
api_key = st.text_input("Enter your Groq api key:",type="password")
if api_key:
    llm = ChatGroq(model="gemma2-9b-it",groq_api_key=api_key)
    session_id = st.text_input("Session_ID",value="default_session")
    
    if "store" not in st.session_state:
        st.session_state.store = {}
    
    uploaded_files = st.file_uploader("Choose a PDF file",type="pdf",accept_multiple_files=True)#upload files
    #storing pdfs temporarily in our local system.
    if uploaded_files:
        documents=[]
        for uploaded_files in uploaded_files:
            temp_pdf = f"./temp.pdf"
            with open(temp_pdf,"wb") as file:
                file.write(uploaded_files.getvalue())
                file_name = uploaded_files.name
                
            loader = PyPDFLoader(temp_pdf)
            docs = loader.load()
            documents.extend(docs)
            
        #splitting the documents and performing embeddings and storing in a vector DB Chroma
        text_splitter = RecursiveCharacterTextSplitter(chunk_size = 5000, chunk_overlap = 200)
        splits = text_splitter.split_documents(documents)
        vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vector_store.as_retriever()
        
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user questions"
            "which might reference context in the chat history,"
            "formulate a standalone question which can be understood,"
            "without the chat history and pdf. Do not answer the question,"
            "Just Reformulate it if needed and otherwise return as it is."
        )
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("user","{input}"),
            ]
        )
        
        #create history retriever for chat_history in messagesPlaceholder
        history_aware_retriever = create_history_aware_retriever(llm,retriever,contextualize_q_prompt)
        
        system_prompt = (
            "you are an helpful assistant for question answering tasks,"
            "use the following pieces of retrieved context to answer,"
            "the question. if you don't know the answer give me a response as that you don't know the answer,"
            "use three line of sentences and keep the answer concise."
            "\n\n"
            "{context}"
        )
        
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",system_prompt),
                MessagesPlaceholder("chat_history"),
                ("user","{input}"),
            ]
        )
        
        question_answer_chain = create_stuff_documents_chain(llm,qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever,question_answer_chain)
        
        def get_session_history(session:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]
        
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )
        
        user_input = st.text_input("enter your question?")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke({"input":user_input},config = {"configurable":{"session_id":session_id}})

            st.write(st.session_state.store)
            st.write("Assistant:",response["answer"])
            st.write("Chat history:", session_history.messages)