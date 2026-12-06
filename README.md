<div align="center"><img width="100%" src="https://capsule-render.vercel.app/api?type=venom&height=240&text=REVIEW%20INTELLIGENCE&fontSize=42&fontColor=ffffff&color=0:090979,50:2457C5,100:00D4FF&stroke=00D4FF&strokeWidth=1&animation=twinkling&desc=AI-powered%20Product%20Review%20Analytics&descAlignY=70&descSize=17" /><a href="#">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=19&duration=2600&pause=900&color=00D4FF&center=true&vCenter=true&width=850&height=55&lines=Turn+thousands+of+reviews+into+clear+insights.;Discover+what+customers+love+and+what+needs+work.;Ask+questions.+Find+evidence.+Make+better+decisions.;NLP+%7C+Machine+Learning+%7C+RAG+%7C+Generative+AI" alt="Animated project tagline" />
</a>
<img src="https://img.shields.io/badge/PROJECT-AI%20%26%20NLP-111827?style=for-the-badge&labelColor=111827&color=2457C5" />
<img src="https://img.shields.io/badge/BACKEND-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/ML-Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
<img src="https://img.shields.io/badge/GENAI-RAG%20%2B%20LLM-7C3AED?style=for-the-badge" />


A complete review analytics platform that helps turn customer feedback into useful product decisions.

<a href="#-overview">Overview</a> •
<a href="#-features">Features</a> •
<a href="#-how-it-works">How it works</a> •
<a href="#-technology">Technology</a> •
<a href="#-setup">Setup</a>
</div>✦ Overview
<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=16&pause=1200&color=8B5CF6&center=true&vCenter=true&width=700&lines=One+dashboard.+Eight+powerful+analysis+areas.;From+raw+CSV+files+to+evidence-based+insights." alt="Animated overview" />
</div>Online stores receive thousands of product reviews. Reading them one by one takes time. Star ratings show whether a customer is happy, but they do not always explain why.

Review Intelligence analyzes customer reviews and helps answer questions like:
- What do customers like about this product?
- What problems are they reporting?
- Are battery, price, delivery, or quality getting negative feedback?
- Which complaints appear again and again?
- What do the actual reviews say about a particular question?
Upload a CSV file and explore the results through an interactive eight-section dashboard.
✨ Features
<table>
<tr>
<td width="50%" valign="top"><h3>📥 Smart CSV Upload</h3>Upload review datasets, detect columns automatically, map columns manually, remove duplicates, and check the cleaning history.
</td>
<td width="50%" valign="top"><h3>😊 Sentiment Analysis</h3>
Classify feedback as Positive, Negative, or Neutral. Compare analysis methods and explore sentiment charts and trends.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>🔎 Aspect-Based Analysis</h3>
Understand opinions about individual features such as product quality, price, battery, design, performance, delivery, and packaging.
</td>
<td width="50%" valign="top"><h3>⚠️ Complaint Detection</h3>
Find repeated complaints, identify important issues, extract key phrases, and group reviews into topics.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>🧠 AI Executive Report</h3>
Generate a structured seven-part report covering customer satisfaction, product strengths, common issues, and possible improvements.
</td>
<td width="50%" valign="top"><h3>💬 Ask Your Reviews — RAG</h3>
Ask questions in everyday language. The system searches relevant reviews and displays evidence used to prepare the answer.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>📊 Model Evaluation</h3>
Compare models using accuracy, precision, recall, F1-score, confusion matrices, and prediction time.
</td>
<td width="50%" valign="top"><h3>🧪 Prompt Experiment Lab</h3>
Compare five prompt strategies and check AI answers for relevance, factual consistency, evidence, completeness, and quality.
</td>
</tr>
</table>🖥️ Dashboard
The application has eight sections, each designed for a different part of review analysis.
Dashboard section	What you can explore
Overview	Total reviews, average rating, sentiment summary, and data preview
Sentiment Analysis	Sentiment distribution, monthly trends, and individual review predictions
Aspect Analysis	Positive and negative feedback for product features
Customer Complaints	Common complaints, priority scores, and discovered topics
AI Insights	Seven-section executive report with supporting review evidence
Ask Your Reviews	Chat with your review dataset using RAG
Model Evaluation	Model comparison, metrics, and confusion matrices
Prompt Experiments	Side-by-side prompt comparison and experiment history


<div align="center">Add your real dashboard screenshots here
</div>
Create a folder named outputs/screenshots/ and add screenshots when available. Then display them like this:
![Dashboard Overview](outputs/screenshots/overview.png)
![Sentiment Analysis](outputs/screenshots/sentiment.png)
![Ask Your Reviews](outputs/screenshots/rag-chatbot.png)
⚡ How It Works
<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=15&pause=1000&color=00D4FF&center=true&vCenter=true&width=650&lines=UPLOAD+%E2%86%92+CLEAN+%E2%86%92+ANALYZE+%E2%86%92+UNDERSTAND;REVIEWS+BECOME+ACTIONABLE+INSIGHTS" alt="Animated workflow" />
</div>```mermaid
flowchart TD
    A["📂 Upload CSV Reviews"] --> B["🧹 Clean & Prepare Data"]
    B --> C["😊 Sentiment Analysis"]
    B --> D["🔎 Aspect Analysis"]
    B --> E["⚠️ Complaint & Topic Detection"]
    C --> F["📊 Analytics Dashboard"]
    D --> F
    E --> F
    B --> G["🔢 Generate Text Embeddings"]
    G --> H["🔍 Search Relevant Reviews"]
    H --> I["💬 RAG Answer with Evidence"]
    F --> J["🧪 Model & Prompt Evaluation"]
```
The main AI concepts — in easy words
Concept	Simple explanation
NLP	Helps a computer work with human language.
Sentiment Analysis	Detects whether a review is positive, negative, or neutral.
ABSA	Finds the opinion about a particular product feature.
TF-IDF	Gives importance to useful words in a collection of text.
NMF	Finds groups of related words to discover common topics.
Embeddings	Convert text into numbers so similar meanings can be compared.
RAG	Searches the reviews first and uses the matching evidence to answer a question.
LLM	An AI model that can understand and generate natural-language text.


🧩 RAG — Ask Your Reviews
<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=16&pause=1300&color=34D399&center=true&vCenter=true&width=700&lines=Ask+your+dataset%3A+%22What+are+the+main+battery+issues%3F%22;Get+an+answer+with+matching+review+evidence." alt="Animated RAG example" />
</div>The chatbot does more than generate a general answer.
1. Reviews are split into smaller text sections.
2. An embedding model converts them into numerical representations.
3. The search system finds reviews related to the question.
4. Dense and keyword-based search results are combined.
5. A relevance check helps avoid answering when useful evidence is missing.
6. The AI provider or local fallback prepares an answer using the retrieved reviews.
The dashboard separates Retrieved Evidence from Generated Interpretation, so users can inspect the reviews behind an answer.
🛠️ Technology
<div align="center">Built with
<img src="https://skillicons.dev/icons?i=python,fastapi,html,css,js,sklearn,pytorch&perline=7" alt="Technology icons" />
<img src="https://img.shields.io/badge/Pandas-Data%20Processing-150458?style=flat-square&logo=pandas&logoColor=white" />
<img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=flat-square&logo=numpy&logoColor=white" />
<img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
<img src="https://img.shields.io/badge/FAISS-Vector%20Search-00A98F?style=flat-square" />
<img src="https://img.shields.io/badge/Google%20Gemini-LLM-4285F4?style=flat-square&logo=googlegemini&logoColor=white" />
<img src="https://img.shields.io/badge/Ollama-Local%20LLM-111111?style=flat-square" /></div>Area	Tools used
Language	Python 3.10+
Backend	FastAPI, Uvicorn
Frontend	HTML5, CSS3, Vanilla JavaScript
Data processing	Pandas, NumPy, Joblib
Machine Learning	Scikit-learn
NLP	NLTK, VADER, TF-IDF, NMF
Deep learning and embeddings	PyTorch, Hugging Face Transformers, all-MiniLM-L6-v2
Vector search	FAISS (optional), NumPy cosine similarity
Generative AI	Gemini, Groq, OpenAI-compatible APIs, Ollama
Testing	Pytest, FastAPI TestClient


📁 Project Structure
NLP project/
│
├── app/
│   ├── main.py
│   ├── session_store.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── styles.css
│       └── app.js
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── domain_validation.py
│   ├── prediction.py
│   ├── sentiment_engine.py
│   ├── aspect_analysis.py
│   ├── complaint_extraction.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   ├── llm_client.py
│   ├── summarization.py
│   ├── evaluation.py
│   ├── genai_evaluation.py
│   └── prompt_experiments.py
│
├── prompts/
├── data/
├── models/
├── reports/
├── tests/
├── utils/
├── requirements.txt
├── .env.example
└── README.md
🚀 Setup & Run
1. Clone the repository
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
cd "NLP project"
Replace the URL with your actual GitHub repository link.
2. Create a virtual environment
python -m venv .venv
Windows:
.venv\Scripts\activate
macOS / Linux:
source .venv/bin/activate
3. Install dependencies
pip install -r requirements.txt
4. Start the application
python app/main.py
Or:
uvicorn app.main:app --reload
5. Open the dashboard
<div align="center">Service	Address
Web dashboard	http://127.0.0.1:8000
API documentation	http://127.0.0.1:8000/docs


</div>🔐 Optional AI Configuration
External API keys are optional. Without them, the project can use its local NLP models and fallback methods.

To use an external AI provider:
1. Copy .env.example to .env.
2. Add your provider settings and API key.
3. Save the file and start the application.
Example configuration:
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
Supported providers include Gemini, Groq, OpenAI-compatible APIs, and local Ollama.

Important: Never upload your real .env file or API keys to GitHub.
📈 Model Results
The saved multi-domain evaluation report records the following results on a held-out test set of 29,904 reviews:
<div align="center">Metric	Recorded result
Accuracy	76.69%
Macro Precision	0.7350
Macro Recall	0.7389
Macro F1-score	0.7343
Negative F1-score	0.8081
Neutral F1-score	0.5338
Positive F1-score	0.8610


</div>These are results from the project's recorded test report. Results on a new uploaded dataset may be different.
🧪 Run Tests
python -m pytest -v
Optional API verification:
python -u -m src.api_verification
Optional model training and audit pipeline:
python src/run_pipeline.py
⚠️ Limitations
- A star rating may not fully match the meaning of a written review.
- Basic text models can struggle with sarcasm and complex sentences.
- Aspect detection may miss feedback that does not use known keywords.
- External AI features need an API key or a running Ollama service.
- The interactive RAG index has a default limit of 1,500 reviews to keep CPU usage manageable.
🔭 Future Improvements
- Fine-tune a smaller transformer model for better sentiment results.
- Add a persistent vector database for saved review collections.
- Create human-checked datasets for better evaluation.
- Add Docker support for easier setup and deployment.
- Compare multiple products using separate review datasets.
<div align="center"><img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=2400&pause=1000&color=00D4FF&center=true&vCenter=true&width=700&height=45&lines=THANKS+FOR+VISITING+THIS+PROJECT!;TURN+CUSTOMER+FEEDBACK+INTO+SMARTER+INSIGHTS." alt="Animated closing message" />Built with Python, NLP, Machine Learning and Generative AI.

<img src="https://capsule-render.vercel.app/api?type=waving&height=130&section=footer&color=0:090979,50:2457C5,100:00D4FF&animation=twinkling" width="100%" alt="Animated
