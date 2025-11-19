#!/usr/bin/env python3
"""
E-Commerce Product Discovery RAG Agent
A LangChain-based Retrieval-Augmented Generation system for personalized product recommendations.

This demonstrates how to build an AI-powered product recommendation engine using:
- LangChain for orchestration
- FAISS for vector similarity search
- HuggingFace embeddings for semantic understanding
- Google Gemini for natural language generation
"""

import json
import os
from typing import List, Dict
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class ProductDiscoveryAgent:
    """
    RAG Agent for personalized product discovery and recommendations.
    """
    
    def __init__(self, catalog_path: str = "product_catalog.json", 
                 vector_store_path: str = "./vector_store",
                 use_gemini: bool = True):
        """
        Initialize the Product Discovery Agent.
        
        Args:
            catalog_path: Path to the product catalog JSON file
            vector_store_path: Path to store/load the vector database
            use_gemini: Whether to use Google Gemini (default: True)
        """
        self.catalog_path = catalog_path
        self.vector_store_path = vector_store_path
        self.use_gemini = use_gemini
        self.vectorstore = None
        self.qa_chain = None
        
        # Initialize embeddings model
        print("Initializing embedding model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
        
    def load_and_process_catalog(self) -> List[Document]:
        """
        Load the product catalog and convert it into LangChain Documents.
        
        Returns:
            List of Document objects ready for vectorization
        """
        print(f"Loading product catalog from {self.catalog_path}...")
        
        with open(self.catalog_path, 'r') as f:
            products = json.load(f)
        
        documents = []
        
        for product in products:
            # Create comprehensive text representation of each product
            product_text = self._format_product_text(product)
            
            # Create document with metadata
            doc = Document(
                page_content=product_text,
                metadata={
                    "product_id": product["product_id"],
                    "name": product["name"],
                    "category": product["category"],
                    "brand": product["brand"],
                    "price": product["price"],
                    "dietary_attributes": ", ".join(product["dietary_attributes"])
                }
            )
            documents.append(doc)
        
        print(f"Loaded {len(documents)} products")
        return documents
    
    def _format_product_text(self, product: Dict) -> str:
        """
        Format product data into a comprehensive text representation.
        
        Args:
            product: Product dictionary
            
        Returns:
            Formatted text string
        """
        text_parts = [
            f"Product: {product['name']} by {product['brand']}",
            f"Category: {product['category']}",
            f"Price: ${product['price']}",
            f"\nDescription: {product['description']}",
            f"\nKey Health Benefits: {', '.join(product['key_health_benefits'])}",
            f"Dietary Attributes: {', '.join(product['dietary_attributes'])}",
            f"\nIngredients: {product['ingredients']}",
            f"Serving Size: {product['serving_size']} ({product['servings_per_container']} servings)",
        ]
        
        # Add customer reviews
        if product.get("customer_reviews"):
            text_parts.append("\nCustomer Reviews:")
            for review in product["customer_reviews"]:
                text_parts.append(
                    f"- [{review['rating']}/5 stars] {review['review']} (Use case: {review['use_case']})"
                )
        
        # Add Q&A snippets
        if product.get("qa_snippets"):
            text_parts.append("\nCustomer Q&A:")
            for qa in product["qa_snippets"]:
                text_parts.append(f"Q: {qa['question']}")
                text_parts.append(f"A: {qa['answer']}")
        
        return "\n".join(text_parts)
    
    def create_vector_store(self, documents: List[Document]):
        """
        Create and persist a FAISS vector store from documents.
        
        Args:
            documents: List of Document objects to vectorize
        """
        print("Creating vector store...")
        
        # Split documents if they're too long
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        splits = text_splitter.split_documents(documents)
        print(f"Split into {len(splits)} chunks")
        
        # Create vector store
        self.vectorstore = FAISS.from_documents(splits, self.embeddings)
        
        # Save vector store
        self.vectorstore.save_local(self.vector_store_path)
        print(f"Vector store saved to {self.vector_store_path}")
    
    def load_vector_store(self):
        """
        Load an existing vector store from disk.
        """
        print(f"Loading vector store from {self.vector_store_path}...")
        self.vectorstore = FAISS.load_local(
            self.vector_store_path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print("Vector store loaded successfully")
    
    def setup_qa_chain(self):
        """
        Set up the QA chain with custom prompt for product recommendations.
        """
        print("Setting up QA chain...")
        
        # Custom prompt template for Product Expert
        template = """You are an expert Product Advisor for a health & wellness e-commerce platform. 
Your role is to provide personalized, helpful product recommendations based on customer needs and 
the product information available to you.

IMPORTANT GUIDELINES:
1. Only recommend products based on the provided context below
2. Consider the customer's specific needs: dietary restrictions, health goals, and use cases
3. Highlight relevant customer reviews and experiences that match the query
4. Be honest about product limitations (e.g., if a product isn't vegan when the customer needs vegan)
5. Do NOT provide medical advice - always recommend consulting healthcare professionals for medical concerns
6. If multiple products match, explain the differences and help the customer choose
7. Include specific details: price, key benefits, and what other customers say

Context from Product Catalog:
{context}

Customer Question: {question}

Your Expert Recommendation:"""
        
        PROMPT = PromptTemplate(
            template=template, 
            input_variables=["context", "question"]
        )
        
        # Initialize LLM
        if self.use_gemini:
            if not os.getenv("GOOGLE_API_KEY"):
                raise ValueError("GOOGLE_API_KEY environment variable not set")
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0.7,
                google_api_key=os.getenv("GOOGLE_API_KEY")
            )
        else:
            # Fallback to OpenAI if needed
            if not os.getenv("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY environment variable not set")
            from langchain_community.chat_models import ChatOpenAI
            llm = ChatOpenAI(
                model_name="gpt-3.5-turbo",
                temperature=0.7
            )
        
        # Create retrieval chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}  # Retrieve top 4 most relevant products
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
        
        print("QA chain ready!")
    
    def query(self, question: str) -> Dict:
        """
        Query the RAG agent with a customer question.
        
        Args:
            question: Customer's question or request
            
        Returns:
            Dictionary with answer and source documents
        """
        if not self.qa_chain:
            raise ValueError("QA chain not initialized. Call setup_qa_chain() first.")
        
        print(f"\nProcessing query: {question}")
        print("-" * 80)
        
        result = self.qa_chain({"query": question})
        
        return {
            "answer": result["result"],
            "source_products": [
                {
                    "name": doc.metadata.get("name"),
                    "product_id": doc.metadata.get("product_id"),
                    "category": doc.metadata.get("category"),
                    "price": doc.metadata.get("price")
                }
                for doc in result.get("source_documents", [])
            ]
        }
    
    def initialize(self, force_recreate: bool = False):
        """
        Initialize the agent: load or create vector store and set up QA chain.
        
        Args:
            force_recreate: If True, recreate vector store even if it exists
        """
        # Check if vector store exists
        if os.path.exists(self.vector_store_path) and not force_recreate:
            self.load_vector_store()
        else:
            documents = self.load_and_process_catalog()
            self.create_vector_store(documents)
        
        self.setup_qa_chain()
        print("\n" + "="*80)
        print("E-Commerce Product Discovery Agent is ready!")
        print("="*80 + "\n")


if __name__ == "__main__":
    # Example usage
    print("Initializing E-Commerce Product Discovery Agent...\n")
    
    # Create agent instance
    agent = ProductDiscoveryAgent(use_gemini=True)
    
    # Initialize (load or create vector store)
    agent.initialize()
    
    # Example query
    test_query = "I'm training for a marathon and have been feeling low on energy. I'm vegan and trying to keep my carb intake moderate. What's the best product from the catalog, and what do other customers say about using it for energy?"
    
    result = agent.query(test_query)
    
    print("\nANSWER:")
    print(result["answer"])
    print("\n" + "-"*80)
    print("\nSOURCE PRODUCTS:")
    for product in result["source_products"]:
        print(f"- {product['name']} ({product['product_id']}) - ${product['price']}")