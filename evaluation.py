"""
AmbedkarGPT - Assignment 2: Comprehensive Evaluation System
Evaluates RAG system performance using multiple metrics and chunking strategies
"""

import json
import os
import time
from typing import List, Dict, Tuple
import numpy as np
from collections import defaultdict

# LangChain imports
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Evaluation metrics imports
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class RAGEvaluator:
    """
    Comprehensive evaluation system for RAG pipeline
    """
    
    def __init__(self, corpus_dir="corpus", test_dataset_path="test_dataset.json"):
        """
        Initialize the evaluator
        
        Args:
            corpus_dir: Directory containing document corpus
            test_dataset_path: Path to test dataset JSON file
        """
        self.corpus_dir = corpus_dir
        self.test_dataset_path = test_dataset_path
        self.test_data = self._load_test_dataset()
        
        # Initialize embeddings model (shared across experiments)
        print("🔄 Loading embeddings model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize LLM
        print("🔄 Initializing Ollama LLM...")
        self.llm = Ollama(model="mistral", temperature=0.1)
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
        print("✅ Evaluator initialized\n")
    
    def _load_test_dataset(self) -> Dict:
        """Load test dataset from JSON file"""
        with open(self.test_dataset_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def create_rag_chain(self, chunk_size: int, chunk_overlap: int, 
                         persist_dir: str) -> Tuple[RetrievalQA, Chroma]:
        """
        Create RAG chain with specified chunking parameters
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            persist_dir: Directory to persist vector store
        
        Returns:
            Tuple of (qa_chain, vectorstore)
        """
        print(f"📚 Loading documents from {self.corpus_dir}...")
        
        # Load all documents
        loader = DirectoryLoader(
            self.corpus_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8'}
        )
        documents = loader.load()
        
        print(f"✅ Loaded {len(documents)} documents")
        print(f"🔪 Splitting into chunks (size={chunk_size}, overlap={chunk_overlap})...")
        
        # Split documents
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n"
        )
        chunks = text_splitter.split_documents(documents)
        print(f"✅ Created {len(chunks)} chunks")
        
        # Create vector store
        print("🗄️  Creating vector store...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=persist_dir
        )
        vectorstore.persist()
        
        # Create prompt template
        prompt_template = """You are an AI assistant answering questions based on Dr. B.R. Ambedkar's works.
Use only the information provided in the context below to answer the question. 
Be concise and factual. If the information is not in the context, say "This information is not available in the provided documents."

Context: {context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        print("✅ RAG chain created\n")
        return qa_chain, vectorstore
    
    # ==================== RETRIEVAL METRICS ====================
    
    def calculate_hit_rate(self, retrieved_docs: List, expected_sources: List[str]) -> float:
        """
        Calculate if at least one correct document was retrieved
        
        Args:
            retrieved_docs: List of retrieved document objects
            expected_sources: List of expected source file names
        
        Returns:
            1.0 if hit, 0.0 otherwise
        """
        if not expected_sources:  # Unanswerable question
            return 1.0
        
        retrieved_sources = [os.path.basename(doc.metadata.get('source', '')) 
                           for doc in retrieved_docs]
        
        for expected in expected_sources:
            if expected in retrieved_sources:
                return 1.0
        return 0.0
    
    def calculate_mrr(self, retrieved_docs: List, expected_sources: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank
        
        Args:
            retrieved_docs: List of retrieved document objects
            expected_sources: List of expected source file names
        
        Returns:
            Reciprocal rank score
        """
        if not expected_sources:
            return 1.0
        
        retrieved_sources = [os.path.basename(doc.metadata.get('source', '')) 
                           for doc in retrieved_docs]
        
        for rank, source in enumerate(retrieved_sources, 1):
            if source in expected_sources:
                return 1.0 / rank
        return 0.0
    
    def calculate_precision_at_k(self, retrieved_docs: List, 
                                 expected_sources: List[str], k: int = 3) -> float:
        """
        Calculate Precision@K
        
        Args:
            retrieved_docs: List of retrieved document objects
            expected_sources: List of expected source file names
            k: Number of top documents to consider
        
        Returns:
            Precision score
        """
        if not expected_sources:
            return 1.0
        
        retrieved_sources = [os.path.basename(doc.metadata.get('source', '')) 
                           for doc in retrieved_docs[:k]]
        
        relevant_count = sum(1 for source in retrieved_sources 
                           if source in expected_sources)
        
        return relevant_count / k if k > 0 else 0.0
    
    # ==================== ANSWER QUALITY METRICS ====================
    
    def calculate_rouge_l(self, generated_answer: str, ground_truth: str) -> float:
        """
        Calculate ROUGE-L score
        
        Args:
            generated_answer: Generated answer from RAG
            ground_truth: Expected answer
        
        Returns:
            ROUGE-L F1 score
        """
        scores = self.rouge_scorer.score(ground_truth, generated_answer)
        return scores['rougeL'].fmeasure
    
    def calculate_bleu(self, generated_answer: str, ground_truth: str) -> float:
        """
        Calculate BLEU score
        
        Args:
            generated_answer: Generated answer from RAG
            ground_truth: Expected answer
        
        Returns:
            BLEU score
        """
        reference = [ground_truth.lower().split()]
        candidate = generated_answer.lower().split()
        
        smoothing = SmoothingFunction().method1
        return sentence_bleu(reference, candidate, smoothing_function=smoothing)
    
    def calculate_cosine_similarity(self, generated_answer: str, ground_truth: str) -> float:
        """
        Calculate semantic similarity using embeddings
        
        Args:
            generated_answer: Generated answer from RAG
            ground_truth: Expected answer
        
        Returns:
            Cosine similarity score
        """
        # Get embeddings
        gen_embedding = self.embeddings.embed_query(generated_answer)
        truth_embedding = self.embeddings.embed_query(ground_truth)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(
            [gen_embedding], 
            [truth_embedding]
        )[0][0]
        
        return float(similarity)
    
    def calculate_answer_relevance(self, question: str, answer: str) -> float:
        """
        Calculate if answer is relevant to question using semantic similarity
        
        Args:
            question: The question asked
            answer: The generated answer
        
        Returns:
            Relevance score (0-1)
        """
        return self.calculate_cosine_similarity(question, answer)
    
    def calculate_faithfulness(self, answer: str, context_docs: List) -> float:
        """
        Calculate faithfulness - how much the answer is grounded in retrieved context
        Simple implementation: check if answer contains info from context
        
        Args:
            answer: Generated answer
            context_docs: Retrieved documents
        
        Returns:
            Faithfulness score (0-1)
        """
        if not context_docs:
            return 0.0
        
        # Combine all context
        full_context = " ".join([doc.page_content for doc in context_docs])
        
        # Calculate similarity between answer and context
        return self.calculate_cosine_similarity(answer, full_context)
    
    # ==================== EVALUATION RUNNER ====================
    
    def evaluate_single_question(self, qa_chain: RetrievalQA, 
                                question_data: Dict) -> Dict:
        """
        Evaluate a single question
        
        Args:
            qa_chain: The QA chain to evaluate
            question_data: Dictionary with question details
        
        Returns:
            Dictionary with all metrics
        """
        question = question_data['question']
        ground_truth = question_data['ground_truth']
        expected_sources = question_data['source_documents']
        answerable = question_data['answerable']
        
        # Get answer from RAG
        try:
            result = qa_chain({"query": question})
            generated_answer = result['result']
            retrieved_docs = result.get('source_documents', [])
        except Exception as e:
            print(f"❌ Error for question {question_data['id']}: {str(e)}")
            return None
        
        # Calculate all metrics
        metrics = {
            'question_id': question_data['id'],
            'question': question,
            'question_type': question_data['question_type'],
            'answerable': answerable,
            'generated_answer': generated_answer,
            'ground_truth': ground_truth,
            'expected_sources': expected_sources,
            'retrieved_sources': [os.path.basename(doc.metadata.get('source', '')) 
                                for doc in retrieved_docs],
            
            # Retrieval metrics
            'hit_rate': self.calculate_hit_rate(retrieved_docs, expected_sources),
            'mrr': self.calculate_mrr(retrieved_docs, expected_sources),
            'precision_at_3': self.calculate_precision_at_k(retrieved_docs, expected_sources, k=3),
            'precision_at_5': self.calculate_precision_at_k(retrieved_docs, expected_sources, k=5),
            
            # Answer quality metrics
            'rouge_l': self.calculate_rouge_l(generated_answer, ground_truth),
            'bleu_score': self.calculate_bleu(generated_answer, ground_truth),
            'cosine_similarity': self.calculate_cosine_similarity(generated_answer, ground_truth),
            'answer_relevance': self.calculate_answer_relevance(question, generated_answer),
            'faithfulness': self.calculate_faithfulness(generated_answer, retrieved_docs)
        }
        
        return metrics
    
    def evaluate_chunking_strategy(self, chunk_size: int, chunk_overlap: int, 
                                   strategy_name: str) -> Dict:
        """
        Evaluate RAG system with specific chunking strategy
        
        Args:
            chunk_size: Chunk size in characters
            chunk_overlap: Overlap size
            strategy_name: Name for this strategy
        
        Returns:
            Dictionary with aggregated results
        """
        print("=" * 80)
        print(f"📊 Evaluating Strategy: {strategy_name}")
        print(f"   Chunk Size: {chunk_size}, Overlap: {chunk_overlap}")
        print("=" * 80)
        
        # Create persist directory
        persist_dir = f"./chroma_db_{strategy_name.lower().replace(' ', '_')}"
        
        # Create RAG chain
        qa_chain, vectorstore = self.create_rag_chain(
            chunk_size, chunk_overlap, persist_dir
        )
        
        # Evaluate all questions
        all_metrics = []
        questions = self.test_data['test_questions']
        
        print(f"\n🔍 Evaluating {len(questions)} questions...\n")
        
        for i, question_data in enumerate(questions, 1):
            print(f"Processing {i}/{len(questions)}: Q{question_data['id']}...", end=' ')
            
            metrics = self.evaluate_single_question(qa_chain, question_data)
            if metrics:
                all_metrics.append(metrics)
                print("✅")
            else:
                print("❌")
            
            # Small delay to avoid overwhelming the system
            time.sleep(0.5)
        
        # Calculate aggregate metrics
        aggregate = self._calculate_aggregate_metrics(all_metrics, strategy_name)
        
        # Clean up vector store
        try:
            import shutil
            shutil.rmtree(persist_dir)
        except:
            pass
        
        return {
            'strategy_name': strategy_name,
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'individual_results': all_metrics,
            'aggregate_metrics': aggregate
        }
    
    def _calculate_aggregate_metrics(self, all_metrics: List[Dict], 
                                    strategy_name: str) -> Dict:
        """Calculate aggregate statistics from individual metrics"""
        
        # Separate answerable and unanswerable questions
        answerable = [m for m in all_metrics if m['answerable']]
        unanswerable = [m for m in all_metrics if not m['answerable']]
        
        def avg(metrics_list, key):
            values = [m[key] for m in metrics_list if key in m]
            return np.mean(values) if values else 0.0
        
        aggregate = {
            'strategy_name': strategy_name,
            'total_questions': len(all_metrics),
            'answerable_questions': len(answerable),
            'unanswerable_questions': len(unanswerable),
            
            # Overall retrieval metrics
            'avg_hit_rate': avg(all_metrics, 'hit_rate'),
            'avg_mrr': avg(all_metrics, 'mrr'),
            'avg_precision_at_3': avg(all_metrics, 'precision_at_3'),
            'avg_precision_at_5': avg(all_metrics, 'precision_at_5'),
            
            # Overall answer quality metrics
            'avg_rouge_l': avg(all_metrics, 'rouge_l'),
            'avg_bleu_score': avg(all_metrics, 'bleu_score'),
            'avg_cosine_similarity': avg(all_metrics, 'cosine_similarity'),
            'avg_answer_relevance': avg(all_metrics, 'answer_relevance'),
            'avg_faithfulness': avg(all_metrics, 'faithfulness'),
            
            # Metrics for answerable questions only
            'answerable_avg_rouge_l': avg(answerable, 'rouge_l'),
            'answerable_avg_bleu': avg(answerable, 'bleu_score'),
            'answerable_avg_cosine_sim': avg(answerable, 'cosine_similarity'),
            
            # Question type breakdown
            'by_question_type': self._metrics_by_type(all_metrics)
        }
        
        return aggregate
    
    def _metrics_by_type(self, all_metrics: List[Dict]) -> Dict:
        """Calculate metrics broken down by question type"""
        by_type = defaultdict(list)
        
        for m in all_metrics:
            by_type[m['question_type']].append(m)
        
        result = {}
        for qtype, metrics in by_type.items():
            result[qtype] = {
                'count': len(metrics),
                'avg_rouge_l': np.mean([m['rouge_l'] for m in metrics]),
                'avg_bleu': np.mean([m['bleu_score'] for m in metrics]),
                'avg_cosine_sim': np.mean([m['cosine_similarity'] for m in metrics]),
                'avg_hit_rate': np.mean([m['hit_rate'] for m in metrics])
            }
        
        return result
    
    def run_comparative_analysis(self) -> Dict:
        """
        Run evaluation across all three chunking strategies
        
        Returns:
            Dictionary with all results
        """
        strategies = [
            {
                'name': 'Small Chunks',
                'chunk_size': 250,
                'chunk_overlap': 25
            },
            {
                'name': 'Medium Chunks',
                'chunk_size': 550,
                'chunk_overlap': 50
            },
            {
                'name': 'Large Chunks',
                'chunk_size': 900,
                'chunk_overlap': 90
            }
        ]
        
        results = {
            'evaluation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'strategies': []
        }
        
        for strategy in strategies:
            strategy_results = self.evaluate_chunking_strategy(
                strategy['chunk_size'],
                strategy['chunk_overlap'],
                strategy['name']
            )
            results['strategies'].append(strategy_results)
            
            print(f"\n✅ Completed {strategy['name']}\n")
        
        return results
    
    def save_results(self, results: Dict, output_file: str = "test_results.json"):
        """Save evaluation results to JSON file"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to {output_file}")
    
    def print_summary(self, results: Dict):
        """Print a summary of evaluation results"""
        print("\n" + "=" * 80)
        print("📈 EVALUATION SUMMARY")
        print("=" * 80)
        
        for strategy_result in results['strategies']:
            agg = strategy_result['aggregate_metrics']
            print(f"\n🔹 {agg['strategy_name']}")
            print(f"   Chunk Size: {strategy_result['chunk_size']}, "
                  f"Overlap: {strategy_result['chunk_overlap']}")
            print(f"   ────────────────────────────────────────")
            print(f"   Retrieval Metrics:")
            print(f"     • Hit Rate:        {agg['avg_hit_rate']:.3f}")
            print(f"     • MRR:             {agg['avg_mrr']:.3f}")
            print(f"     • Precision@3:     {agg['avg_precision_at_3']:.3f}")
            print(f"     • Precision@5:     {agg['avg_precision_at_5']:.3f}")
            print(f"   Answer Quality:")
            print(f"     • ROUGE-L:         {agg['avg_rouge_l']:.3f}")
            print(f"     • BLEU:            {agg['avg_bleu_score']:.3f}")
            print(f"     • Cosine Sim:      {agg['avg_cosine_similarity']:.3f}")
            print(f"     • Relevance:       {agg['avg_answer_relevance']:.3f}")
            print(f"     • Faithfulness:    {agg['avg_faithfulness']:.3f}")
        
        print("\n" + "=" * 80)


def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("🎯 AmbedkarGPT - Comprehensive Evaluation System")
    print("=" * 80)
    
    # Initialize evaluator
    evaluator = RAGEvaluator(
        corpus_dir="corpus",
        test_dataset_path="test_dataset.json"
    )
    
    # Run comparative analysis
    print("\n🚀 Starting comparative analysis across chunking strategies...\n")
    results = evaluator.run_comparative_analysis()
    
    # Save results
    evaluator.save_results(results, "test_results.json")
    
    # Print summary
    evaluator.print_summary(results)
    
    print("\n✅ Evaluation complete!")
    print("📁 Check 'test_results.json' for detailed results")
    print("📝 See 'results_analysis.md' for insights and recommendations\n")


if __name__ == "__main__":
    main()
