# 🤖 TalentMatch AI — ATS Resume Screening System

An intelligent AI-powered recruitment system that screens and ranks resumes using NLP and Machine Learning.

## 🎯 What This Project Does

- Cleans and preprocesses resume text using NLP
- Extracts technical skills from resumes automatically
- Calculates how well a resume matches a job description (Cosine Similarity)
- Ranks all candidates by their ATS score

## 📁 Project Structure

```
TalentMatch-AI/
├── data/
│   └── ats_resume_dataset_elite_v3.csv     ← dataset (6000 resumes)
├── notebooks/
│   └── TalentMatch_AI_Complete.ipynb       ← MAIN notebook (start here!)
├── screenshots/                            ← saved charts
├── preprocess.py                           ← text cleaning functions
├── skill_extractor.py                      ← skill detection functions
├── matcher.py                              ← TF-IDF + cosine similarity
├── main.py                                 ← run from terminal
└── requirements.txt                        ← libraries list
```

## 🚀 How to Run

1. Open Anaconda Navigator → activate **TalentMatch** environment
2. Launch **Jupyter Notebook**
3. Navigate to `notebooks/TalentMatch_AI_Complete.ipynb`
4. Run cells one by one (Shift + Enter)

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| pandas | Load and manage dataset |
| numpy | Numerical operations |
| matplotlib, seaborn | Data visualization |
| nltk | Stopwords, lemmatization |
| scikit-learn | TF-IDF, Cosine Similarity |

## 📊 Dataset

- **6000 resumes** with job descriptions
- Columns: resume text, skills, experience, education, job role, final score, shortlisted

## 👨‍💻 Skills Demonstrated

Natural Language Processing, TF-IDF Vectorization, Cosine Similarity,
Feature Engineering, Candidate Ranking, Data Visualization, Python
