"""
Generates a synthetic student performance dataset matching the data
generation logic described in Chapter 3, Section 3.2.2, and the balanced
class distribution reported in Chapter 5 (18.43% - 21.53% per grade) of
the project report.

Approach:
    1. Sample `grade` first from a near-uniform distribution over
       {A, B, C, D, F} (matches the 18.43%-21.53% split reported).
    2. Sample `total_score` within the numeric band implied by that grade
       (A: 85-100, B: 70-85, C: 55-70, D: 40-55, F: 0-40).
    3. Derive `weekly_self_study_hours`, `attendance_percentage`, and
       `class_participation` as noisy functions of total_score, so they
       behave as realistic (imperfect) behavioral predictors of the
       score/grade rather than being independent of it.

Columns:
    student_id               - unique identifier
    weekly_self_study_hours  - 0-40
    attendance_percentage    - 50-100
    class_participation      - 0-10
    total_score               - 0-100
    grade                     - A / B / C / D / F
"""

import numpy as np
import pandas as pd

N_RECORDS = 1_000_000
RANDOM_STATE = 42

GRADE_PROBS = {"A": 0.1843, "B": 0.2153, "C": 0.2000, "D": 0.1980, "F": 0.2024}
SCORE_BANDS = {"A": (85, 100), "B": (70, 85), "C": (55, 70), "D": (40, 55), "F": (0, 40)}


def generate_dataset(n=N_RECORDS, seed=RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    student_id = np.arange(1, n + 1)

    # Step 1: sample grade labels first, to guarantee the reported class balance
    grades = np.array(list(GRADE_PROBS.keys()))
    probs = np.array(list(GRADE_PROBS.values()))
    grade = rng.choice(grades, size=n, p=probs)

    # Step 2: sample total_score uniformly within the band for the assigned grade
    lows = np.array([SCORE_BANDS[g][0] for g in grade])
    highs = np.array([SCORE_BANDS[g][1] for g in grade])
    total_score = rng.uniform(lows, highs)
    # keep the top band inclusive of 100 and avoid a hard wall at each threshold
    total_score = np.clip(total_score + rng.normal(0, 1.5, size=n), 0, 100)

    # Step 3: derive behavioral indicators as noisy, imperfect functions of score
    weekly_self_study_hours = 2 + 0.33 * total_score + rng.normal(0, 4.5, size=n)
    weekly_self_study_hours = np.clip(weekly_self_study_hours, 0, 40)

    attendance_percentage = 50 + 0.5 * total_score + rng.normal(0, 5.5, size=n)
    attendance_percentage = np.clip(attendance_percentage, 50, 100)

    class_participation = 1 + 0.08 * total_score + rng.normal(0, 1.3, size=n)
    class_participation = np.clip(class_participation, 0, 10)

    df = pd.DataFrame(
        {
            "student_id": student_id,
            "weekly_self_study_hours": weekly_self_study_hours.round(2),
            "attendance_percentage": attendance_percentage.round(2),
            "class_participation": class_participation.round(2),
            "total_score": total_score.round(2),
            "grade": grade,
        }
    )

    # Introduce a small amount of missing data to mirror a "real-world"
    # dataset and justify the mean-imputation step described in Chapter 3.3.1
    missing_frac = 0.002
    for col in ["weekly_self_study_hours", "attendance_percentage", "class_participation"]:
        missing_idx = rng.choice(df.index, size=int(n * missing_frac), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = "/home/claude/student_perf_app/data/student_performance.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} records to {out_path}")
    print("\nGrade distribution:")
    print((df["grade"].value_counts(normalize=True).sort_index() * 100).round(2))
    print("\nMissing values:")
    print(df.isna().sum())
