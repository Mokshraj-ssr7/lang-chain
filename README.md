# AmbedkarGPT - RAG Q&A System

A Retrieval-Augmented Generation system for querying Dr. B.R. Ambedkar's speeches using AI.

## 🚀 Tech Stack

- **LangChain** - RAG framework
- **ChromaDB** - Vector database for document storage
- **HuggingFace Embeddings** - sentence-transformers/all-MiniLM-L6-v2
- **Ollama + Mistral 7B** - Local LLM for answer generation
- **Python 3.13** - Core programming language

## 📋 What It Does

- Interactive command-line Q&A system
- Searches through 6 speeches by Dr. B.R. Ambedkar
- Provides answers with source citations
- Evaluation framework with 8 metrics (ROUGE, BLEU, MRR, Hit Rate, etc.)
- Tests 3 chunking strategies (Small/Medium/Large)

## ⚡ Quick Install

```powershell
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task

# 2. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install Ollama and pull Mistral model
# Download from: https://ollama.ai
ollama pull mistral

# 5. Run the system
python main.py
```

## 📁 Project Files

- `main.py` - Interactive Q&A system
- `evaluation.py` - Performance evaluation with metrics
- `corpus/` - 6 speech documents
- `test_dataset.json` - 25 test questions
- `requirements.txt` - Python dependencies

## 👤 Author

**Internship Assignment for Kalpit Pvt Ltd, UK**  
Contact: kalpiksingh2005@gmail.com
