from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from lsa_based_irsystem import LSAInformationRetrieval
from evaluation import Evaluation

import json
import matplotlib.pyplot as plt
import os
import time
import argparse
import numpy as np
from sys import version_info

# Input compatibility for Python 2 and Python 3
if version_info.major == 3:
    pass
elif version_info.major == 2:
    try:
        input = raw_input
    except NameError:
        pass
else:
    print("Unknown python version - input function not safe")


class LSAParameterEvaluator:

    def __init__(self, args):
        self.args = args
        
        self.tokenizer = Tokenization()
        self.sentenceSegmenter = SentenceSegmentation()
        self.inflectionReducer = InflectionReduction()
        self.stopwordRemover = StopwordRemoval()
        
        self.informationRetriever = LSAInformationRetrieval()
        self.evaluator = Evaluation()
        
        # List of k values to evaluate
        self.k_values = range(100, self.args.max_k + 1, 100)
        
        # Initialize data structures for storing metrics
        self.precision_values = {}
        self.recall_values = {}
        self.fscore_values = {}
        self.map_values = {}
        self.ndcg_values = {}
        
        # Create output folder for this run
        self.output_folder = self.args.out_folder
        os.makedirs(self.output_folder, exist_ok=True)

    def segmentSentences(self, text):
        """Call the required sentence segmenter"""
        if self.args.segmenter == "naive":
            return self.sentenceSegmenter.naive(text)
        elif self.args.segmenter == "punkt":
            return self.sentenceSegmenter.punkt(text)

    def tokenize(self, text):
        """Call the required tokenizer"""
        if self.args.tokenizer == "naive":
            return self.tokenizer.naive(text)
        elif self.args.tokenizer == "ptb":
            return self.tokenizer.pennTreeBank(text)

    def reduceInflection(self, text):
        """Call the required stemmer/lemmatizer"""
        return self.inflectionReducer.reduce(text)

    def removeStopwords(self, text):
        """Call the required stopword remover"""
        return self.stopwordRemover.fromList(text)

    def preprocessQueries(self, queries):
        """Preprocess the queries"""
        # Segment queries
        segmentedQueries = [self.segmentSentences(query) for query in queries]
        
        # Tokenize queries
        tokenizedQueries = [self.tokenize(query) for query in segmentedQueries]
        
        # Stem/Lemmatize queries
        reducedQueries = [self.reduceInflection(query) for query in tokenizedQueries]
        
        # Remove stopwords from queries
        stopwordRemovedQueries = [self.removeStopwords(query) for query in reducedQueries]
        
        return stopwordRemovedQueries

    def preprocessDocs(self, docs):
        """Preprocess the documents"""
        # Segment docs
        segmentedDocs = [self.segmentSentences(doc) for doc in docs]
        
        # Tokenize docs
        tokenizedDocs = [self.tokenize(doc) for doc in segmentedDocs]
        
        # Stem/Lemmatize docs
        reducedDocs = [self.reduceInflection(doc) for doc in tokenizedDocs]
        
        # Remove stopwords from docs
        stopwordRemovedDocs = [self.removeStopwords(doc) for doc in reducedDocs]
        
        return stopwordRemovedDocs

    def evaluateForKValues(self):
        """
        Evaluate the IR system for different values of k (LSA dimensions)
        and plot metrics
        """
        start_time = time.time()
        
        # Read queries
        queries_json = json.load(open(self.args.dataset + "cran_queries.json", 'r'))[:]
        query_ids = [item["query number"] for item in queries_json]
        queries = [item["query"] for item in queries_json]
        
        # Process queries
        processedQueries = self.preprocessQueries(queries)
        
        # Read documents
        docs_json = json.load(open(self.args.dataset + "cran_docs.json", 'r'))[:]
        doc_ids = [item["id"] for item in docs_json]
        docs = [item["body"] for item in docs_json]
        
        # Process documents
        processedDocs = self.preprocessDocs(docs)
        
        # Read relevance judgments
        qrels = json.load(open(self.args.dataset + "cran_qrels.json", 'r'))[:]
        
        # For each k value, build index and evaluate
        for k in self.k_values:
            print(f"\nEvaluating LSA with k={k} dimensions")
            
            # Build index with current k
            self.informationRetriever.buildIndex(processedDocs, doc_ids, k=k)
            
            # Rank documents for queries
            doc_IDs_ordered = self.informationRetriever.rank(processedQueries)
            
            # Initialize metric lists for this k
            self.precision_values[k] = []
            self.recall_values[k] = []
            self.fscore_values[k] = []
            self.map_values[k] = []
            self.ndcg_values[k] = []
            
            # Calculate metrics for different retrieval sizes
            for n in range(1, 11):
                precision = self.evaluator.meanPrecision(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.precision_values[k].append(precision)
                
                recall = self.evaluator.meanRecall(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.recall_values[k].append(recall)
                
                fscore = self.evaluator.meanFscore(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.fscore_values[k].append(fscore)
                
                map_score = self.evaluator.meanAveragePrecision(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.map_values[k].append(map_score)
                
                ndcg = self.evaluator.meanNDCG(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.ndcg_values[k].append(ndcg)
                
                print(f"k={k}, n={n}: Precision={precision:.4f}, Recall={recall:.4f}, F-score={fscore:.4f}, MAP={map_score:.4f}, nDCG={ndcg:.4f}")
        
        # Plot metrics across different k values
        self.plotResults()
        
        end_time = time.time()
        print(f"\nTotal evaluation time: {end_time - start_time:.2f} seconds")

    def plotResults(self):
        """Plot the evaluation metrics for different k values"""
        # Common x-axis for all plots
        x = list(range(1, 11))
        
        # Create figure with subplots
        fig, axs = plt.subplots(3, 2, figsize=(15, 20))
        
        # Plot Precision at different n for each k
        for k in self.k_values:
            axs[0, 0].plot(x, self.precision_values[k], marker='o', label=f'k={k}')
        axs[0, 0].set_title('Precision@n for different k values')
        axs[0, 0].set_xlabel('n')
        axs[0, 0].set_ylabel('Precision')
        axs[0, 0].legend()
        axs[0, 0].grid(True)
        
        # Plot Recall at different n for each k
        for k in self.k_values:
            axs[0, 1].plot(x, self.recall_values[k], marker='o', label=f'k={k}')
        axs[0, 1].set_title('Recall@n for different k values')
        axs[0, 1].set_xlabel('n')
        axs[0, 1].set_ylabel('Recall')
        axs[0, 1].legend()
        axs[0, 1].grid(True)
        
        # Plot F-score at different n for each k
        for k in self.k_values:
            axs[1, 0].plot(x, self.fscore_values[k], marker='o', label=f'k={k}')
        axs[1, 0].set_title('F-score@n for different k values')
        axs[1, 0].set_xlabel('n')
        axs[1, 0].set_ylabel('F-score')
        axs[1, 0].legend()
        axs[1, 0].grid(True)
        
        # Plot MAP at different n for each k
        for k in self.k_values:
            axs[1, 1].plot(x, self.map_values[k], marker='o', label=f'k={k}')
        axs[1, 1].set_title('MAP@n for different k values')
        axs[1, 1].set_xlabel('n')
        axs[1, 1].set_ylabel('MAP')
        axs[1, 1].legend()
        axs[1, 1].grid(True)
        
        # Plot nDCG at different n for each k
        for k in self.k_values:
            axs[2, 0].plot(x, self.ndcg_values[k], marker='o', label=f'k={k}')
        axs[2, 0].set_title('nDCG@n for different k values')
        axs[2, 0].set_xlabel('n')
        axs[2, 0].set_ylabel('nDCG')
        axs[2, 0].legend()
        axs[2, 0].grid(True)
        
        # Plot best k value at each n for each metric
        axs[2, 1].remove()  # Remove the last subplot
        
        # Save individual plots
        plt.savefig(os.path.join(self.output_folder, 'metrics_by_k.png'))
        plt.close()
        
        # Create additional plots for comparing metrics at specific n values
        self.plotMetricsVsK()
        
    def plotMetricsVsK(self):
        """Plot metrics vs k values for different n values"""
        # For n=5 and n=10
        for n_idx, n in enumerate([5, 10]):
            # Adjust for 0-indexing
            idx = n - 1
            
            # Extract metrics at n for all k values
            k_list = list(self.k_values)
            precision_at_n = [self.precision_values[k][idx] for k in k_list]
            recall_at_n = [self.recall_values[k][idx] for k in k_list]
            fscore_at_n = [self.fscore_values[k][idx] for k in k_list]
            map_at_n = [self.map_values[k][idx] for k in k_list]
            ndcg_at_n = [self.ndcg_values[k][idx] for k in k_list]
            
            # Create plot
            plt.figure(figsize=(10, 8))
            plt.plot(k_list, precision_at_n, marker='o', label=f'Precision@{n}')
            plt.plot(k_list, recall_at_n, marker='s', label=f'Recall@{n}')
            plt.plot(k_list, fscore_at_n, marker='^', label=f'F-score@{n}')
            plt.plot(k_list, map_at_n, marker='*', label=f'MAP@{n}')
            plt.plot(k_list, ndcg_at_n, marker='D', label=f'nDCG@{n}')
            
            plt.title(f'Metrics vs LSA Dimensions (k) at n={n}')
            plt.xlabel('LSA Dimensions (k)')
            plt.ylabel('Metric Value')
            plt.legend()
            plt.grid(True)
            plt.xticks(k_list)
            
            plt.savefig(os.path.join(self.output_folder, f'metrics_vs_k_at_n{n}.png'))
            plt.close()
        
        # Create a summary of best k values for each metric
        self.summarizeBestK()
            
    def summarizeBestK(self):
        """Generate a summary of best k values for each metric at n=5 and n=10"""
        summary_table = {
            'Metric': ['Precision', 'Recall', 'F-score', 'MAP', 'nDCG'],
            'Best k at n=5': [],
            'Best k at n=10': []
        }
        
        for n_idx, n in enumerate([5, 10]):
            idx = n - 1
            k_list = list(self.k_values)
            
            # Find best k for each metric
            best_k_precision = k_list[np.argmax([self.precision_values[k][idx] for k in k_list])]
            best_k_recall = k_list[np.argmax([self.recall_values[k][idx] for k in k_list])]
            best_k_fscore = k_list[np.argmax([self.fscore_values[k][idx] for k in k_list])]
            best_k_map = k_list[np.argmax([self.map_values[k][idx] for k in k_list])]
            best_k_ndcg = k_list[np.argmax([self.ndcg_values[k][idx] for k in k_list])]
            
            summary_table[f'Best k at n={n}'] = [best_k_precision, best_k_recall, best_k_fscore, best_k_map, best_k_ndcg]
        
        # Save summary to file
        with open(os.path.join(self.output_folder, 'best_k_summary.txt'), 'w') as f:
            f.write("Summary of Best k Values:\n")
            f.write("-" * 50 + "\n")
            
            # Header
            f.write(f"{'Metric':<10} | {'Best k at n=5':<15} | {'Best k at n=10':<15}\n")
            f.write("-" * 50 + "\n")
            
            # Data
            for i in range(len(summary_table['Metric'])):
                metric = summary_table['Metric'][i]
                best_k_5 = summary_table['Best k at n=5'][i]
                best_k_10 = summary_table['Best k at n=10'][i]
                f.write(f"{metric:<10} | {best_k_5:<15} | {best_k_10:<15}\n")
        
        # Also print to console
        print("\nSummary of Best k Values:")
        print("-" * 50)
        print(f"{'Metric':<10} | {'Best k at n=5':<15} | {'Best k at n=10':<15}")
        print("-" * 50)
        for i in range(len(summary_table['Metric'])):
            metric = summary_table['Metric'][i]
            best_k_5 = summary_table['Best k at n=5'][i]
            best_k_10 = summary_table['Best k at n=10'][i]
            print(f"{metric:<10} | {best_k_5:<15} | {best_k_10:<15}")
        

if __name__ == "__main__":
    # Create an argument parser
    parser = argparse.ArgumentParser(description='LSA Parameter Evaluation')
    
    # Define arguments
    parser.add_argument('-dataset', default="cranfield/", 
                       help="Path to the dataset folder")
    parser.add_argument('-out_folder', default="output_lsa_param_eval/", 
                       help="Path to output folder")
    parser.add_argument('-segmenter', default="punkt",
                       help="Sentence Segmenter Type [naive|punkt]")
    parser.add_argument('-tokenizer', default="ptb",
                       help="Tokenizer Type [naive|ptb]")
    parser.add_argument('-max_k', type=int, default=1000,
                       help="Maximum value of k (LSA dimensions) to evaluate")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Create evaluator and run evaluation
    evaluator = LSAParameterEvaluator(args)
    evaluator.evaluateForKValues()