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
<td width="50%" valign="top"><h3>😊 Sentiment Analysis</h3>Classify feedback as Positive, Negative, or Neutral. Compare analysis methods and explore sentiment charts and trends.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>🔎 Aspect-Based Analysis</h3>Understand opinions about individual features such as product quality, price, battery, design, performance, delivery, and packaging.
</td>
<td width="50%" valign="top"><h3>⚠️ Complaint Detection</h3>Find repeated complaints, identify important issues, extract key phrases, and group reviews into topics.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>🧠 AI Executive Report</h3>Generate a structured seven-part report covering customer satisfaction, product strengths, common issues, and possible improvements.
</td>
<td width="50%" valign="top"><h3>💬 Ask Your Reviews — RAG</h3>Ask questions in everyday language. The system searches relevant reviews and displays evidence used to prepare the answer.
</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>📊 Model Evaluation</h3>Compare models using accuracy, precision, recall, F1-score, confusion matrices, and prediction time.
</td>
<td width="50%" valign="top"><h3>🧪 Prompt Experiment Lab</h3>Compare five prompt strategies and check AI answers for relevance, factual consistency, evidence, completeness, and quality.
</td>
</tr>
</table>🖥️ Dashboard
The application has eight sections, each designed for a different part of review analysis.
Dashboard section	What you can exploreOverview	Total reviews, average rating, sentiment summary, and data previewSentiment Analysis	Sentiment distribution, monthly trends, and individual review predictionsAspect Analysis	Positive and negative feedback for product featuresCustomer Complaints	Common complaints, priority scores, and discovered topicsAI Insights	Seven-section executive report with supporting review evidenceAsk Your Reviews	Chat with your review dataset using RAGModel Evaluation	Model comparison, metrics, and confusion matricesPrompt Experiments	Side-by-side prompt comparison and experiment history
<div align="center">Add your real dashboard screenshots here
</div>Create a folder named outputs/screenshots/ and add screenshots when available. Then display them like this:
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
