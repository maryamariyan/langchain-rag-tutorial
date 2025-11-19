# E-Commerce Product Discovery RAG Agent

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **A learning project** exploring how RAG (Retrieval-Augmented Generation) works with product data. Great for understanding LangChain basics.

## What This Is

A hands-on tutorial showing how to:
- Connect an LLM to your own data (not just its training data)
- Use vector search to find relevant information
- Build a basic question-answering system with LangChain

**Example query it handles:**
> "I'm vegan, training for a marathon, need energy, low-carb"

The system retrieves relevant products and generates a response citing customer reviews.

**What this is NOT:**
- ⚠️ Not production-ready (no error handling, security, or compliance)
- ⚠️ Not a replacement for proper e-commerce search
- ⚠️ Not suitable for health/medical recommendations without legal review

**Use this to:** Learn RAG concepts, experiment with LangChain, prototype ideas.

---

## 📋 What's Implemented

### LangChain Components

- **DocumentLoaders**: Custom JSON loader converting product catalog to LangChain Documents
- **Embeddings**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (90MB model)
- **VectorStore**: FAISS for efficient similarity search with persistent storage
- **RetrievalQA Chain**: Complete RAG pipeline with custom prompt template
- **LLM**: Google Gemini 2.5 Flash (free tier: 1,500 requests/day)

### Features Demonstrated

- **Multi-constraint retrieval**: Handles queries with multiple requirements (e.g., vegan + low-carb + energy + marathon training)
- **Source citation**: Shows which products were retrieved and used in the response
- **Custom prompting**: System prompt guides LLM to act as "Product Expert" with safety disclaimers
- **Customer review integration**: Cites relevant reviews from similar use cases
- **Persistent vector store**: Saves FAISS index to disk for fast subsequent runs

## 🗂️ Project Structure

```
langchain-sample/
├── product_catalog.json    # Synthetic product data (8 products)
├── rag_agent.py           # Main RAG agent implementation
├── test_agent.py          # Full RAG demo (3 test queries)
├── test_gemini_simple.py  # Quick API test (verify setup works)
├── requirements.txt       # Python dependencies
├── .env.example          # Environment variable template
├── LICENSE               # MIT License
├── README.md             # This file
└── vector_store/         # FAISS index (created on first run)
```

## ⚡ Quick Start (5 minutes)

### Option A: Jump Right In (Full Demo)

```bash
# 1. Clone and navigate
git clone <your-repo-url>
cd langchain-sample

# 2. Setup environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Get FREE Gemini API key (30 seconds)
# Visit: https://aistudio.google.com/app/apikey
# Click "Create API Key" → Copy it

# 4. Set API key
export GOOGLE_API_KEY='your-key-here'

# 5. Run the full demo!
python test_agent.py
```

**Expected runtime:** ~2 minutes first run (downloads models), ~10 seconds after

### Option B: Test First (Recommended for Learners)

Prefer to verify things work step-by-step? Start here:

```bash
# After steps 1-4 above, test your API key first:
python test_gemini_simple.py
```

**What this does:**
- ✅ Verifies your API key works
- ✅ Shows available Gemini models  
- ✅ Tests a simple query (10 seconds)
- ✅ Builds confidence before the full RAG system

**Then run the full demo:**
```bash
python test_agent.py
```

**Why two scripts?** 
- `test_gemini_simple.py` - Minimal test, isolates API issues
- `test_agent.py` - Full RAG demo with vector search

---

## 🚀 Detailed Setup Instructions

### 1. Install Dependencies

```bash
# Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

**Requirements:**
- Python 3.9+ (3.10+ recommended)
- ~2GB disk space (for models)
- Internet connection (first run only)

### 2. Get Google Gemini API Key (FREE)

1. Visit https://aistudio.google.com/app/apikey
2. Sign in with Google account
3. Click "Create API Key"
4. Copy the key (starts with `AIza...`)

**Free Tier Limits:**
- ✅ 1,500 requests/day
- ✅ 1 million tokens/day
- ✅ No credit card required

### 3. Set API Key

```bash
export GOOGLE_API_KEY='your-api-key-here'
```

**Note:** This sets the key for your current terminal session only. You'll need to re-export it if you open a new terminal.

**Security tip:** Never commit API keys to git. The export method keeps your key out of files.

### 4. Run the Test Script

```bash
python test_agent.py
```

**What happens:**
1. Downloads embedding model (~90MB, first run only)
2. Loads 8 products from catalog
3. Creates vector embeddings
4. Saves FAISS index to disk
5. Runs 3 test queries
6. Shows personalized recommendations

**Performance:**
- First run: ~2 minutes (model download)
- Subsequent runs: ~10 seconds
- Cost: $0.00 (free tier)

## 📝 Example Test Query

**Query:**
> "I'm a vegan athlete. What products would you recommend for overall performance and recovery?"

**Expected Behavior:**
- Retrieves vegan products suitable for athletes
- Highlights customer reviews from athletes
- Provides professional, non-medical recommendations
- Addresses all query constraints (vegan, athlete, performance, recovery)

**Use Case:** This demonstrates multi-constraint product search in e-commerce, where customers have specific dietary needs, fitness goals, and preferences.

## 🏗️ Architecture

### Data Flow

```
Product Catalog (JSON)
    ↓
Document Loader (custom)
    ↓
Text Splitter (RecursiveCharacterTextSplitter)
    ↓
Embeddings (HuggingFace)
    ↓
Vector Store (FAISS)
    ↓
Retriever (similarity search, k=4)
    ↓
RetrievalQA Chain (with custom prompt)
    ↓
LLM (GPT-3.5-turbo)
    ↓
Personalized Response
```

### Key Components

#### 1. Product Catalog (`product_catalog.json`)
- 8 synthetic health & wellness products with realistic attributes
- Includes: name, category, price, benefits, dietary attributes
- Customer reviews with specific use cases (marathon training, vegan diet, etc.)
- Q&A snippets for additional context
- **Note:** This is sample data for demonstration purposes

#### 2. RAG Agent (`rag_agent.py`)
- `ProductDiscoveryAgent` class encapsulating all RAG functionality
- Methods:
  - `load_and_process_catalog()`: Converts JSON to LangChain Documents
  - `create_vector_store()`: Builds FAISS index with embeddings
  - `setup_qa_chain()`: Configures RetrievalQA with custom prompt
  - `query()`: Processes customer questions and returns recommendations

#### 3. Custom Prompt Template
```python
template = """You are an expert Product Advisor for a health & wellness e-commerce platform...

IMPORTANT GUIDELINES:
1. Only recommend products based on the provided context
2. Consider dietary restrictions, health goals, and use cases
3. Highlight relevant customer reviews
4. Be honest about product limitations
5. Do NOT provide medical advice
6. Include specific details: price, benefits, customer feedback
..."""
```

## 🧪 Testing

The `test_agent.py` script includes:

1. **Required Test**: Marathon training + vegan + low-carb + energy query
2. **Additional Tests**:
   - Joint health for runners
   - Comprehensive vegan athletic support

Each test demonstrates:
- Multi-constraint retrieval
- Context-aware recommendations
- Professional response quality

## 📊 Product Catalog Highlights

| Product | Category | Key Features | Price |
|---------|----------|--------------|-------|
| Vegan Protein Powder | Sports Nutrition | Low carb, energy, marathon reviews | $29.99 |
| Vegan BCAA | Sports Nutrition | Zero carb, endurance, marathon reviews | $44.99 |
| Electrolyte Mix | Sports Nutrition | Zero carb, vegan, marathon reviews | $44.99 |
| Iron Plus | Supplements | Vegan, energy, runner reviews | $19.99 |
| Omega-3 Fish Oil | Supplements | Joint support, athletic recovery | $39.99 |

## 🔧 Customization

### Using Different Embeddings
```python
from langchain_community.embeddings import OpenAIEmbeddings

agent = ProductDiscoveryAgent()
agent.embeddings = OpenAIEmbeddings()
```

### Using Different Vector Stores
```python
from langchain_community.vectorstores import Chroma

# Modify create_vector_store() method to use Chroma instead of FAISS
```

### Using Different LLMs
```python
from langchain_community.chat_models import ChatAnthropic

# In setup_qa_chain(), replace ChatOpenAI with ChatAnthropic
llm = ChatAnthropic(model="claude-3-sonnet-20240229")
```

## 🎓 Learning Outcomes

This project demonstrates:

1. **RAG Architecture**: Complete implementation of retrieval-augmented generation for e-commerce
2. **LangChain Mastery**: Proper use of Documents, Embeddings, VectorStores, Chains
3. **Prompt Engineering**: Safety-focused, domain-specific prompts for product recommendations
4. **Vector Databases**: FAISS for efficient similarity search
5. **Production Considerations**: Persistent storage, error handling, modularity
6. **Multi-Constraint Search**: Handling complex queries with multiple filters (dietary, price, use-case)
7. **Customer Review Integration**: Leveraging user-generated content for personalized recommendations

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)

## 🤝 Extending This Project

Ideas for enhancement:
1. **Expand the catalog**: Add more products with diverse categories
2. **Add filters**: Implement price range, brand, rating filters
3. **Conversation memory**: Enable multi-turn conversations with context
4. **Different domains**: Adapt for electronics, fashion, or other e-commerce verticals
5. **Hybrid search**: Combine semantic search with traditional filters
6. **A/B testing**: Compare different embedding models or LLMs
7. **User feedback loop**: Incorporate user ratings to improve recommendations

## 📄 License

MIT License - See LICENSE file for details.

This is a demonstration project for educational purposes. The product data is synthetic and for learning only.

---

**Built with LangChain 🦜🔗 | Powered by Google Gemini 2.5 Flash 🤖 | Vector Search by FAISS 🔍**

---

## 💡 About This Project

This project was created as a learning exercise to explore:
- How RAG systems work conceptually
- Basic LangChain patterns and components
- Vector search with embeddings
- Prompt engineering techniques

**Disclaimer:** This is educational code. Production use would require:
- Proper error handling and validation
- Security review (especially for health/medical content)
- Legal compliance (FDA, FTC, GDPR, etc.)
- Performance optimization and monitoring
- User testing and feedback loops

Feel free to fork and experiment!