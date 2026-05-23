# ============================================================
# main.py
# Run this file to use the TalentMatch AI System.
# It lets you paste a job description and automatically
# finds and ranks the best matching candidates.
# ============================================================

import pandas as pd
from preprocess import full_preprocess
from skill_extractor import extract_skills, skill_match_percentage
from matcher import rank_candidates


def load_data(filepath):
    """Loads the dataset from a CSV file."""
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} resumes.")
    return df


def preprocess_dataset(df):
    """Cleans all resume and job description text in the dataset."""
    print("\nCleaning and preprocessing text...")
    df['cleaned_resume'] = df['resume_text'].apply(full_preprocess)
    df['cleaned_job'] = df['job_description'].apply(full_preprocess)
    print("  Text preprocessing done.")
    return df


def run_ats_system(df, job_description_input, top_n=10):
    """
    The main ATS engine:
    1. Cleans the input job description
    2. Ranks candidates by similarity
    3. Calculates skill match for each candidate
    4. Prints the top results
    """
    print("\n" + "="*60)
    print("   TalentMatch AI - ATS Screening System")
    print("="*60)

    # Step 1: Clean the job description
    cleaned_jd = full_preprocess(job_description_input)
    job_skills = extract_skills(job_description_input)
    print(f"\nJob Skills Detected: {job_skills}")

    # Step 2: Rank all candidates
    print("\nRanking candidates by semantic similarity...")
    top_candidates = rank_candidates(df, cleaned_jd, top_n=top_n)

    # Step 3: Calculate skill match scores for top candidates
    results = []
    for _, row in top_candidates.iterrows():
        resume_skills = extract_skills(str(row['resume_text']))
        skill_score = skill_match_percentage(resume_skills, job_skills)

        results.append({
            'Resume ID'       : row['resume_id'],
            'Job Role'        : row['job_role'],
            'Experience (yrs)': row['experience_years'],
            'Education'       : row['education_level'],
            'Similarity Score': round(row['computed_similarity'], 3),
            'Skill Match %'   : f"{int(skill_score * 100)}%",
            'Shortlisted'     : 'YES' if row['shortlisted'] == 1 else 'NO',
        })

    # Step 4: Show results
    results_df = pd.DataFrame(results)
    print("\nTop Candidates:\n")
    print(results_df.to_string(index=False))
    print("\n" + "="*60)

    return results_df


# ---- Run the system ----
if __name__ == "__main__":
    # Load dataset
    df = load_data("data/ats_resume_dataset_elite_v3.csv")

    # Preprocess all text
    df = preprocess_dataset(df)

    # Example job description (you can change this!)
    sample_job = """
    We are looking for a Machine Learning Engineer.
    Required skills: Python, TensorFlow, scikit-learn, Machine Learning, NLP, SQL, Docker.
    Experience required: 2+ years.
    Must have knowledge of deep learning and model deployment.
    """

    # Run ATS and show top 10 candidates
    final_results = run_ats_system(df, sample_job, top_n=10)
