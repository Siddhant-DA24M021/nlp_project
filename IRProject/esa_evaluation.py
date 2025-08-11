from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from esa_based_irsystem import ESAInformationRetrieval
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


class ESAParameterEvaluator:

    def __init__(self, args):
        self.args = args
        
        self.tokenizer = Tokenization()
        self.sentenceSegmenter = SentenceSegmentation()
        self.inflectionReducer = InflectionReduction()
        self.stopwordRemover = StopwordRemoval()
        
        self.informationRetriever = ESAInformationRetrieval()
        self.evaluator = Evaluation()
        
        # List of num_concepts values to evaluate
        self.concept_values = range(100, self.args.max_concepts + 1, 100)
        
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

    def evaluateForConceptValues(self):
        """
        Evaluate the IR system for different values of num_concepts (ESA dimensions)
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
        
        # For each num_concepts value, build index and evaluate
        for num_concepts in self.concept_values:
            print(f"\nEvaluating ESA with num_concepts={num_concepts}")
            
            # Build index with current num_concepts
            self.informationRetriever.buildIndex(processedDocs, doc_ids, num_concepts=num_concepts)
            
            # Rank documents for queries
            doc_IDs_ordered = self.informationRetriever.rank(processedQueries)
            
            # Initialize metric lists for this num_concepts
            self.precision_values[num_concepts] = []
            self.recall_values[num_concepts] = []
            self.fscore_values[num_concepts] = []
            self.map_values[num_concepts] = []
            self.ndcg_values[num_concepts] = []
            
            # Calculate metrics for different retrieval sizes
            for n in range(1, 11):
                precision = self.evaluator.meanPrecision(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.precision_values[num_concepts].append(precision)
                
                recall = self.evaluator.meanRecall(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.recall_values[num_concepts].append(recall)
                
                fscore = self.evaluator.meanFscore(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.fscore_values[num_concepts].append(fscore)
                
                map_score = self.evaluator.meanAveragePrecision(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.map_values[num_concepts].append(map_score)
                
                ndcg = self.evaluator.meanNDCG(
                    doc_IDs_ordered, query_ids, qrels, n)
                self.ndcg_values[num_concepts].append(ndcg)
                
                print(f"num_concepts={num_concepts}, n={n}: Precision={precision:.4f}, Recall={recall:.4f}, F-score={fscore:.4f}, MAP={map_score:.4f}, nDCG={ndcg:.4f}")
        
        # Plot metrics across different num_concepts values
        self.plotResults()
        
        end_time = time.time()
        print(f"\nTotal evaluation time: {end_time - start_time:.2f} seconds")

    def plotResults(self):
        """Plot the evaluation metrics for different num_concepts values"""
        # Common x-axis for all plots
        x = list(range(1, 11))
        
        # Create figure with subplots
        fig, axs = plt.subplots(3, 2, figsize=(15, 20))
        
        # Plot Precision at different n for each num_concepts
        for num_concepts in self.concept_values:
            axs[0, 0].plot(x, self.precision_values[num_concepts], marker='o', label=f'concepts={num_concepts}')
        axs[0, 0].set_title('Precision@n for different concept values')
        axs[0, 0].set_xlabel('n')
        axs[0, 0].set_ylabel('Precision')
        axs[0, 0].legend()
        axs[0, 0].grid(True)
        
        # Plot Recall at different n for each num_concepts
        for num_concepts in self.concept_values:
            axs[0, 1].plot(x, self.recall_values[num_concepts], marker='o', label=f'concepts={num_concepts}')
        axs[0, 1].set_title('Recall@n for different concept values')
        axs[0, 1].set_xlabel('n')
        axs[0, 1].set_ylabel('Recall')
        axs[0, 1].legend()
        axs[0, 1].grid(True)
        
        # Plot F-score at different n for each num_concepts
        for num_concepts in self.concept_values:
            axs[1, 0].plot(x, self.fscore_values[num_concepts], marker='o', label=f'concepts={num_concepts}')
        axs[1, 0].set_title('F-score@n for different concept values')
        axs[1, 0].set_xlabel('n')
        axs[1, 0].set_ylabel('F-score')
        axs[1, 0].legend()
        axs[1, 0].grid(True)
        
        # Plot MAP at different n for each num_concepts
        for num_concepts in self.concept_values:
            axs[1, 1].plot(x, self.map_values[num_concepts], marker='o', label=f'concepts={num_concepts}')
        axs[1, 1].set_title('MAP@n for different concept values')
        axs[1, 1].set_xlabel('n')
        axs[1, 1].set_ylabel('MAP')
        axs[1, 1].legend()
        axs[1, 1].grid(True)
        
        # Plot nDCG at different n for each num_concepts
        for num_concepts in self.concept_values:
            axs[2, 0].plot(x, self.ndcg_values[num_concepts], marker='o', label=f'concepts={num_concepts}')
        axs[2, 0].set_title('nDCG@n for different concept values')
        axs[2, 0].set_xlabel('n')
        axs[2, 0].set_ylabel('nDCG')
        axs[2, 0].legend()
        axs[2, 0].grid(True)
        
        # Remove the last subplot
        axs[2, 1].remove()
        
        # Save individual plots
        plt.savefig(os.path.join(self.output_folder, 'metrics_by_concepts.png'))
        plt.close()
        
        # Create additional plots for comparing metrics at specific n values
        self.plotMetricsVsConcepts()
        
    def plotMetricsVsConcepts(self):
        """Plot metrics vs concept values for different n values"""
        # For n=5 and n=10
        for n_idx, n in enumerate([5, 10]):
            # Adjust for 0-indexing
            idx = n - 1
            
            # Extract metrics at n for all num_concepts values
            concept_list = list(self.concept_values)
            precision_at_n = [self.precision_values[num_concepts][idx] for num_concepts in concept_list]
            recall_at_n = [self.recall_values[num_concepts][idx] for num_concepts in concept_list]
            fscore_at_n = [self.fscore_values[num_concepts][idx] for num_concepts in concept_list]
            map_at_n = [self.map_values[num_concepts][idx] for num_concepts in concept_list]
            ndcg_at_n = [self.ndcg_values[num_concepts][idx] for num_concepts in concept_list]
            
            # Create plot
            plt.figure(figsize=(10, 8))
            plt.plot(concept_list, precision_at_n, marker='o', label=f'Precision@{n}')
            plt.plot(concept_list, recall_at_n, marker='s', label=f'Recall@{n}')
            plt.plot(concept_list, fscore_at_n, marker='^', label=f'F-score@{n}')
            plt.plot(concept_list, map_at_n, marker='*', label=f'MAP@{n}')
            plt.plot(concept_list, ndcg_at_n, marker='D', label=f'nDCG@{n}')
            
            plt.title(f'Metrics vs ESA Concepts at n={n}')
            plt.xlabel('Number of Concepts')
            plt.ylabel('Metric Value')
            plt.legend()
            plt.grid(True)
            plt.xticks(concept_list)
            
            plt.savefig(os.path.join(self.output_folder, f'metrics_vs_concepts_at_n{n}.png'))
            plt.close()
        
        # Create a summary of best concept values for each metric
        self.summarizeBestConcepts()
            
    def summarizeBestConcepts(self):
        """Generate a summary of best concept values for each metric at n=5 and n=10"""
        summary_table = {
            'Metric': ['Precision', 'Recall', 'F-score', 'MAP', 'nDCG'],
            'Best concepts at n=5': [],
            'Best concepts at n=10': []
        }
        
        for n_idx, n in enumerate([5, 10]):
            idx = n - 1
            concept_list = list(self.concept_values)
            
            # Find best concept value for each metric
            best_concepts_precision = concept_list[np.argmax([self.precision_values[num_concepts][idx] for num_concepts in concept_list])]
            best_concepts_recall = concept_list[np.argmax([self.recall_values[num_concepts][idx] for num_concepts in concept_list])]
            best_concepts_fscore = concept_list[np.argmax([self.fscore_values[num_concepts][idx] for num_concepts in concept_list])]
            best_concepts_map = concept_list[np.argmax([self.map_values[num_concepts][idx] for num_concepts in concept_list])]
            best_concepts_ndcg = concept_list[np.argmax([self.ndcg_values[num_concepts][idx] for num_concepts in concept_list])]
            
            summary_table[f'Best concepts at n={n}'] = [best_concepts_precision, best_concepts_recall, best_concepts_fscore, best_concepts_map, best_concepts_ndcg]
        
        # Save summary to file
        with open(os.path.join(self.output_folder, 'best_concepts_summary.txt'), 'w') as f:
            f.write("Summary of Best Concept Values:\n")
            f.write("-" * 60 + "\n")
            
            # Header
            f.write(f"{'Metric':<10} | {'Best concepts at n=5':<20} | {'Best concepts at n=10':<20}\n")
            f.write("-" * 60 + "\n")
            
            # Data
            for i in range(len(summary_table['Metric'])):
                metric = summary_table['Metric'][i]
                best_concepts_5 = summary_table['Best concepts at n=5'][i]
                best_concepts_10 = summary_table['Best concepts at n=10'][i]
                f.write(f"{metric:<10} | {best_concepts_5:<20} | {best_concepts_10:<20}\n")
        
        # Also print to console
        print("\nSummary of Best Concept Values:")
        print("-" * 60)
        print(f"{'Metric':<10} | {'Best concepts at n=5':<20} | {'Best concepts at n=10':<20}")
        print("-" * 60)
        for i in range(len(summary_table['Metric'])):
            metric = summary_table['Metric'][i]
            best_concepts_5 = summary_table['Best concepts at n=5'][i]
            best_concepts_10 = summary_table['Best concepts at n=10'][i]
            print(f"{metric:<10} | {best_concepts_5:<20} | {best_concepts_10:<20}")


if __name__ == "__main__":
    # Create an argument parser
    parser = argparse.ArgumentParser(description='ESA Parameter Evaluation')
    
    # Define arguments
    parser.add_argument('-dataset', default="cranfield/", 
                       help="Path to the dataset folder")
    parser.add_argument('-out_folder', default="output_esa_param_eval/", 
                       help="Path to output folder")
    parser.add_argument('-segmenter', default="punkt",
                       help="Sentence Segmenter Type [naive|punkt]")
    parser.add_argument('-tokenizer', default="ptb",
                       help="Tokenizer Type [naive|ptb]")
    parser.add_argument('-max_concepts', type=int, default=1000,
                       help="Maximum value of concept dimensions to evaluate")
    
    # Parse arguments
    args = parser.parse_args()
    
    # Create evaluator and run evaluation
    evaluator = ESAParameterEvaluator(args)
    evaluator.evaluateForConceptValues()