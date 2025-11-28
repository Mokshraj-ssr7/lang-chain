"""
Quick Test Script - Verify AmbedkarGPT Setup
Run this to ensure everything is working before full evaluation
"""

import sys

def test_imports():
    """Test if all required packages are installed"""
    print("🔍 Testing imports...")
    try:
        import langchain
        print("  ✅ LangChain")
        
        from langchain_community.embeddings import HuggingFaceEmbeddings
        print("  ✅ HuggingFace Embeddings")
        
        from langchain_community.vectorstores import Chroma
        print("  ✅ ChromaDB")
        
        from langchain_community.llms import Ollama
        print("  ✅ Ollama")
        
        from rouge_score import rouge_scorer
        print("  ✅ ROUGE Score")
        
        import nltk
        print("  ✅ NLTK")
        
        from sklearn.metrics.pairwise import cosine_similarity
        print("  ✅ Scikit-learn")
        
        print("\n✅ All imports successful!\n")
        return True
    except ImportError as e:
        print(f"\n❌ Import failed: {e}")
        print("Run: pip install -r requirements.txt")
        return False


def test_ollama():
    """Test if Ollama is accessible"""
    print("🔍 Testing Ollama connection...")
    try:
        from langchain_community.llms import Ollama
        llm = Ollama(model="mistral")
        
        # Try a simple generation
        response = llm.invoke("Say 'Hello'")
        print("  ✅ Ollama is working!")
        print(f"  Response: {response[:50]}...")
        return True
    except Exception as e:
        print(f"\n❌ Ollama test failed: {e}")
        print("\nTroubleshooting:")
        print("1. Is Ollama installed? Run: ollama --version")
        print("2. Is Mistral pulled? Run: ollama pull mistral")
        print("3. Is Ollama running? Run: ollama serve")
        return False


def test_embeddings():
    """Test if embeddings model works"""
    print("\n🔍 Testing embeddings model...")
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Test embedding generation
        test_text = "This is a test."
        embedding = embeddings.embed_query(test_text)
        
        print(f"  ✅ Embeddings working! Vector size: {len(embedding)}")
        return True
    except Exception as e:
        print(f"\n❌ Embeddings test failed: {e}")
        return False


def test_file_structure():
    """Test if all required files are present"""
    print("\n🔍 Testing file structure...")
    import os
    
    required_files = [
        "main.py",
        "evaluation.py",
        "speech.txt",
        "test_dataset.json",
        "requirements.txt",
        "README.md",
        "results_analysis.md"
    ]
    
    required_dirs = [
        "corpus"
    ]
    
    corpus_files = [
        "corpus/speech1.txt",
        "corpus/speech2.txt",
        "corpus/speech3.txt",
        "corpus/speech4.txt",
        "corpus/speech5.txt",
        "corpus/speech6.txt"
    ]
    
    all_good = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✅ {file}")
        else:
            print(f"  ❌ {file} - MISSING!")
            all_good = False
    
    for dir in required_dirs:
        if os.path.exists(dir):
            print(f"  ✅ {dir}/")
        else:
            print(f"  ❌ {dir}/ - MISSING!")
            all_good = False
    
    for file in corpus_files:
        if os.path.exists(file):
            print(f"  ✅ {file}")
        else:
            print(f"  ❌ {file} - MISSING!")
            all_good = False
    
    if all_good:
        print("\n✅ All required files present!")
    
    return all_good


def test_basic_rag():
    """Test basic RAG functionality"""
    print("\n🔍 Testing basic RAG pipeline...")
    try:
        from main import setup_rag_system, ask_question
        
        print("  Setting up RAG system (this may take a minute)...")
        qa_chain = setup_rag_system()
        
        print("  Asking test question...")
        result = ask_question(qa_chain, "What is the real remedy for caste?")
        
        print("\n  ✅ Basic RAG test successful!")
        return True
    except Exception as e:
        print(f"\n❌ RAG test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("=" * 70)
    print("🧪 AmbedkarGPT Setup Verification")
    print("=" * 70)
    print()
    
    tests = [
        ("File Structure", test_file_structure),
        ("Python Imports", test_imports),
        ("Embeddings Model", test_embeddings),
        ("Ollama LLM", test_ollama),
        ("Basic RAG", test_basic_rag)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ {test_name} crashed: {e}")
            results.append((test_name, False))
        print()
    
    # Summary
    print("=" * 70)
    print("📊 Test Summary")
    print("=" * 70)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\nResults: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to run the full system.")
        print("\nNext steps:")
        print("  1. Run Assignment 1: python main.py")
        print("  2. Run Assignment 2: python evaluation.py")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
        print("See SETUP.md for troubleshooting guide.")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
