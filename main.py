"""
AmbedkarGPT - Assignment 1: Basic RAG System
A simple command-line Q&A system using LangChain, ChromaDB, and Ollama
"""

import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama


def setup_rag_system(file_path="speech.txt", chunk_size=500, chunk_overlap=50):
    """
    Set up the complete RAG system with document loading, chunking, 
    embedding, and retrieval components.
    
    Args:
        file_path: Path to the text file to process
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
    
    Returns:
        RetrievalQA chain object
    """
    print("🔄 Loading document...")
    # Step 1: Load the text file
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    print(f"✅ Loaded {len(documents)} document(s)")
    
    print("\n🔄 Splitting text into chunks...")
    # Step 2: Split text into manageable chunks
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separator="\n"
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    
    print("\n🔄 Creating embeddings (this may take a moment)...")
    # Step 3: Create embeddings using HuggingFace
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    print("✅ Embeddings model loaded")
    
    print("\n🔄 Building vector store with ChromaDB...")
    # Step 4: Create and populate vector store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectorstore.persist()
    print("✅ Vector store created and persisted")
    
    print("\n🔄 Initializing Ollama LLM (Mistral 7B)...")
    # Step 5: Initialize the LLM
    llm = Ollama(
        model="mistral",
        temperature=0.1  # Lower temperature for more factual responses
    )
    print("✅ LLM initialized")
    
    print("\n🔄 Creating RAG chain...")
    # Step 7: Create a simple RAG function
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    def qa_chain(query_dict):
        """Simple QA function using retriever and LLM"""
        question = query_dict.get("query", "")
        
        # Retrieve relevant documents
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt
        prompt = f"""You are answering based ONLY on the provided context.
If answer is not in context, respond: "This information is not available in the provided documents."

Context: {context}

Question: {question}

Answer:"""
        
        # Get answer from LLM
        answer = llm.invoke(prompt)
        
        return {
            "result": answer,
            "source_documents": docs
        }
    
    print("✅ RAG system ready!\n")
    
    return qa_chain


def ask_question(qa_chain, question):
    """
    Ask a question to the RAG system and return the answer.
    
    Args:
        qa_chain: The RetrievalQA chain
        question: The question to ask
    
    Returns:
        Dictionary with answer and source documents
    """
    print(f"\n❓ Question: {question}")
    print("🔍 Searching for relevant information...\n")
    
    result = qa_chain({"query": question})
    
    print(f"💡 Answer: {result['result']}\n")
    
    # Display source documents
    if result.get('source_documents'):
        print("📚 Sources:")
        for i, doc in enumerate(result['source_documents'], 1):
            print(f"  [{i}] {doc.page_content[:100]}...")
    
    return result


def main():
    """
    Main function to run the interactive Q&A system
    """
    print("=" * 70)
    print("🙏 Welcome to AmbedkarGPT - Interactive Q&A System")
    print("=" * 70)
    print("\nThis system answers questions based on Dr. B.R. Ambedkar's speech:")
    print("'Annihilation of Caste' excerpt\n")
    
    # Initialize the RAG system
    qa_chain = setup_rag_system()
    
    print("=" * 70)
    print("You can now ask questions! (Type 'quit' or 'exit' to stop)")
    print("=" * 70)
    
    # Example questions
    example_questions = [
        "What is the real remedy to destroy the caste system?",
        "What is Ambedkar's ideal society?",
        "What analogy does Ambedkar use for social reform?"
    ]
    
    print("\n💡 Example questions you can ask:")
    for i, q in enumerate(example_questions, 1):
        print(f"  {i}. {q}")
    
    # Interactive loop
    while True:
        print("\n" + "-" * 70)
        user_question = input("\n🤔 Your question: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thank you for using AmbedkarGPT! Goodbye!")
            break
        
        if not user_question:
            print("⚠️  Please enter a question.")
            continue
        
        try:
            ask_question(qa_chain, user_question)
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please make sure Ollama is running and the Mistral model is installed.")


if __name__ == "__main__":
    main()
