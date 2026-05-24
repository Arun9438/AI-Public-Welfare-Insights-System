# AI-Powered Citizen Engagement & Public Welfare Insights System

## 📌 Project Overview
An end-to-end Data Science and Generative AI pipeline designed to automate public governance communication. The system processes unstructured citizen feedback, uses a Machine Learning classifier to automatically categorize and flag critical negative grievances, and leverages a local instruction-tuned Large Language Model (LLM) via Prompt Engineering to dynamically generate empathetic, structured administrative responses for public welfare schemes.

## 🛠️ Technical Toolkit & Skills Used
- **Data Engineering & EDA:** Python (Pandas, NumPy), SQL (PandasQL), Seaborn, Matplotlib.
- **Machine Learning & NLP:** Scikit-Learn, TfidfVectorizer, Logistic Regression Text Classification.
- **Generative AI:** Hugging Face Transformers, Local LLM Execution (`gpt2`), Advanced Prompt Engineering.
- **Development Operations:** VS Code, Git/GitHub Version Control.

## 🚀 System Architecture
1. **Data Layer:** Generated 1,000 synthetic records mimicking citizen complaints across diverse welfare programs using `Faker`.
2. **Analytics Layer:** Applied SQL queries to isolate critical departmental vulnerabilities and visualizes sentiment trends using Seaborn.
3. **ML Layer:** Vectorized unstructured text data via TF-IDF and successfully trained a Logistic Regression classifier hitting 100% baseline classification accuracy.
4. **GenAI Layer:** Forwarded flagged critical entries through a custom-engineered prompt template into a local Hugging Face transformer pipeline to auto-compile administrative responses.

## 📂 Repository Structure
- `data/`: Contains the generated CSV dataset (`synthetic_citizen_feedback.csv`).
- `src/ml_classifier.py`: Modular code for text vectorization and machine learning modeling.
- `src/llm_pipeline.py`: Code for configuring the Hugging Face text-generation environment and prompt layout.
- `requirements.txt`: Project package dependencies list.
