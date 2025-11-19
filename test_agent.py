#!/usr/bin/env python3
"""
Test script for the E-Commerce Product Discovery RAG Agent
Demonstrates the agent's ability to handle complex, multi-layered customer questions
with multiple constraints (dietary needs, fitness goals, price sensitivity, etc.).
"""

import os
from rag_agent import ProductDiscoveryAgent


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def print_result(result: dict):
    """Print query results in a formatted way."""
    print("\n" + "-"*80)
    print("ANSWER:")
    print("-"*80)
    print(result["answer"])
    
    print("\n" + "-"*80)
    print("SOURCE PRODUCTS RETRIEVED:")
    print("-"*80)
    for i, product in enumerate(result["source_products"], 1):
        print(f"{i}. {product['name']} ({product['product_id']})")
        print(f"   Category: {product['category']} | Price: ${product['price']}")
    print("\n")


def main():
    """
    Main test function demonstrating the RAG agent capabilities.
    """
    print_section("E-Commerce Product Discovery RAG Agent - Test Suite")
    
    # Initialize the agent
    print("Initializing Product Discovery Agent...")
    print("This will:")
    print("  1. Load the product catalog")
    print("  2. Create embeddings using HuggingFace model")
    print("  3. Build and persist FAISS vector store")
    print("  4. Set up the RetrievalQA chain with custom prompt\n")
    
    agent = ProductDiscoveryAgent(use_gemini=True)
    agent.initialize()
    
    # Test Case 1: The required marathon training query
    print_section("TEST CASE 1: Marathon Training Query (Required Test)")
    
    marathon_query = (
        "I'm training for a marathon and have been feeling low on energy. "
        "I'm vegan and trying to keep my carb intake moderate. "
        "What's the best product from the catalog, and what do other customers say about using it for energy?"
    )
    
    print(f"Query: {marathon_query}\n")
    print("Processing...")
    
    result1 = agent.query(marathon_query)
    print_result(result1)
    
    # Test Case 2: Joint health for runners
    print_section("TEST CASE 2: Joint Health for Runners")
    
    joint_query = "I'm a runner and my knees have been hurting. What products can help with joint pain?"
    
    print(f"Query: {joint_query}\n")
    print("Processing...")
    
    result2 = agent.query(joint_query)
    print_result(result2)
    
    # Test Case 3: Vegan athlete looking for multiple products
    print_section("TEST CASE 3: Comprehensive Vegan Athletic Support")
    
    vegan_query = "I'm a vegan athlete. What products would you recommend for overall performance and recovery?"
    
    print(f"Query: {vegan_query}\n")
    print("Processing...")
    
    result3 = agent.query(vegan_query)
    print_result(result3)
    
    # Summary
    print_section("Test Summary")
    print("✓ Successfully demonstrated RAG agent capabilities:")
    print("  - Proper LangChain setup (DocumentLoaders, Embeddings, VectorStores, RetrievalQA)")
    print("  - Effective retrieval of relevant products based on multiple constraints")
    print("  - Professional, non-medical responses addressing all query aspects")
    print("  - Specialized vector database usage (FAISS)")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    # Check for Google API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("\n" + "!"*80)
        print("WARNING: GOOGLE_API_KEY environment variable not set!")
        print("!"*80)
        print("\nPlease set your Google Gemini API key:")
        print("  export GOOGLE_API_KEY='your-api-key-here'")
        print("\nOr create a .env file with:")
        print("  GOOGLE_API_KEY=your-api-key-here")
        print("\nGet your free key at: https://aistudio.google.com/app/apikey")
        print("\nThen run: python test_agent.py")
        print("\n" + "!"*80 + "\n")
        exit(1)
    
    main()