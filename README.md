<div align="center"><!-- Animated header -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=190&section=header&text=Product%20Review%20Intelligence&fontSize=34&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Turn%20customer%20reviews%20into%20clear%20product%20insights&descAlignY=60&descSize=14" alt="Animated project header" /><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&pause=1000&color=36BCF7&center=true&vCenter=true&width=750&lines=Understand+what+customers+really+think.;Find+common+complaints+and+product+strengths.;Ask+questions+about+reviews+with+RAG.;Get+clear+insights+from+large+CSV+files." alt="Typing animation" />






An AI-powered system that reads product reviews, finds useful patterns, and explains what customers like or dislike.
</div>✨ What is this project?
Online stores receive thousands of customer reviews. Reading every review takes time, and a simple star rating does not explain the exact reason behind a customer's opinion.

This project helps solve that problem.

Upload a product review CSV file and the system can:
- Identify whether reviews are Positive, Negative, or Neutral.
- Find which product features customers like or dislike.
- Detect common complaints and important issues.
- Create a simple AI-generated report from review data.
- Answer questions using the uploaded reviews as evidence.
- Compare different machine learning models and AI prompts.
In simple words: it turns a large list of reviews into information that a product team can understand and use.
🚀 Main Features
<table>
<tr>
<td width="50%">📂 1. Upload Review Data
- Upload your own CSV file.
- Automatically find common review columns.
- Choose columns manually when needed.
- Remove duplicate and empty reviews.
</td>
<td width="50%">😊 2. Sentiment Analysis
- Classify reviews as Positive, Negative, or Neutral.
- Compare multiple analysis methods.
- View sentiment charts and trends.
- Inspect the result for one review.
</td>
</tr>
<tr>
<td width="50%">🔍 3. Aspect Analysis
- Check feedback about product quality, price, battery, design, and more.
- Find positive and negative comments for each feature.
- View smaller details such as camera, display, and heating.
</td>
<td width="50%">⚠️ 4. Complaint Detection
- Find repeated customer complaints.
- Give issues a priority level.
- Discover common topics using NMF.
- View complaint patterns over time.
</td>
</tr>
<tr>
<td width="50%">🧠 5. AI Insights
- Create a report with seven clear sections.
- Show product strengths and weak points.
- Suggest areas that may need improvement.
- Use review evidence instead of making unsupported claims.
</td>
<td width="50%">💬 6. Ask Your Reviews (RAG)
- Ask questions in normal language.
- Search for useful reviews with hybrid retrieval.
- Show the review evidence behind an answer.
- Reduce unsupported answers with a relevance check.
</td>
</tr>
<tr>
<td width="50%">📊 7. Model Evaluation
- Compare sentiment models.
- View accuracy, precision, recall, and F1-score.
- Check confusion matrices and prediction time.
- Avoid reporting made-up scores when labels are missing.
</td>
<td width="50%">🧪 8. Prompt Experiments
- Compare five prompt strategies.
- Score AI answers using six quality checks.
- Review citation and consistency checks.
- Keep a history of experiments.
</td>
</tr>
</table>🖥️ Dashboard Pages
The web app has eight main sections:
Page	What it shows
Overview	Main statistics, review samples, and data checks
Sentiment Analysis	Sentiment charts, trends, and review predictions
Aspect Analysis	Customer opinions about product features
Customer Complaints	Common issues, topics, and priority levels
AI Insights	A structured report based on review evidence
Ask Your Reviews	A chatbot that answers questions about reviews
Model Evaluation	Model scores, confusion matrices, and latency
Prompt Experiments	Comparison of different AI prompt styles


Tip: Add your own dashboard screenshots in outputs/screenshots/ and show them here when available.

⚙️ How it works
```mermaid
flowchart TD
    A[Upload review CSV] --> B[Clean and prepare reviews]
    B --> C[Analyze sentiment]
    B --> D[Find product aspects]
    B --> E[Find complaints and topics]
    C --> F[Dashboard and reports]
    D --> F
    E --> F
    B --> G[Create review embeddings]
    G --> H[Search relevant reviews]
    H --> I[RAG question and answer]
    F --> J[Model and prompt evaluation]
```
A few technologies explained simply
- NLP: Helps the computer understand written customer reviews.
- Sentiment Analysis: Finds whether a review sounds positive, negative, or neutral.
- ABSA: Checks the opinion about a specific feature, such as battery or camera.
- NMF: Groups words and reviews to discover common topics.
- Embeddings: Convert text into number-based representations so similar reviews can be found.
- RAG: Searches for relevant reviews first, then uses that evidence to prepare an answer.
- LLM: A language model that can write summaries and natural-language answers.
🧰 Tech Stack
Area	Tools
Programming	Python 3.10+
Backend	FastAPI, Uvicorn
Frontend	HTML5, CSS3, Vanilla JavaScript
Data handling	Pandas, NumPy
Machine Learning	Scikit-learn
NLP	NLTK, VADER, TF-IDF, NMF
Text embeddings	PyTorch, Hugging Face Transformers, all-MiniLM-L6-v2
Vector search	FAISS (optional), NumPy
Generative AI	Gemini, Groq, OpenAI-compatible APIs, Ollama
Charts	SVG, CSS, Matplotlib, Seaborn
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
▶️ Run the Project Locally
1. Get the project
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
cd "NLP project"
Replace the GitHub link with your repository link.
2. Create a virtual environment
python -m venv .venv
Activate it on Windows:
.venv\Scripts\activate
On macOS or Linux:
source .venv/bin/activate
3. Install the required packages
pip install -r requirements.txt
4. Start the application
python app/main.py
Or use Uvicorn:
uvicorn app.main:app --reload
5. Open the app
- Dashboard: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
🔑 Optional AI API Setup
The project can run without an external AI API key. Local NLP and fallback features are available.

To use an external AI provider:
1. Copy .env.example and name the copy .env.
2. Add the API key for the provider you want to use.
3. Set the provider in your environment configuration.
Example:
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_api_key_here
Supported options include Gemini, Groq, OpenAI-compatible APIs, and local Ollama. Keep your real .env file private and never upload API keys to GitHub.
📈 Model Evaluation
The saved multi-domain model report records these results on a held-out test set of 29,904 reviews:
Metric	Result
Accuracy	76.69%
Macro Precision	0.7350
Macro Recall	0.7389
Macro F1-score	0.7343
Negative F1-score	0.8081
Neutral F1-score	0.5338
Positive F1-score	0.8610


These are results from the recorded held-out evaluation, not a guarantee that every newly uploaded dataset will get the same scores.
🧪 Run Tests
python -m pytest -v
Optional API verification:
python -u -m src.api_verification
⚠️ Current Limitations
- Star ratings do not always match the real meaning of a review.
- Basic text models may miss sarcasm and complex sentences.
- Aspect detection uses known words and rules, so it may miss some indirect comments.
- External AI features need a valid API key or a running local Ollama service.
- The interactive RAG index has a default limit of 1,500 reviews to keep CPU usage manageable.
🔮 Future Improvements
- Fine-tune a smaller transformer model to improve sentiment predictions.
- Add a persistent vector database for saved review collections.
- Build stronger human-checked test data for aspect analysis and RAG answers.
- Add Docker support for easier setup and deployment.
- Add product-to-product comparison across multiple review datasets.
🌟 Why this project?
This project brings together Machine Learning, NLP, Generative AI, RAG, model evaluation, and a complete web dashboard in one practical application.

Instead of only predicting a review's sentiment, it also tries to explain:
- What do customers like?
- What problems do they report?
- Which product features need attention?
- What do the actual reviews say about a question?
<div align="center">Thanks for visiting!
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=16&pause=1200&color=36BCF7&center=true&vCenter=true&width=500&lines=Made+to+turn+feedback+into+better+insights.;Keep+learning.+Keep+building." alt="Closing typing animation" /><img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=100&section=footer" alt="Animated footer" /></div>
