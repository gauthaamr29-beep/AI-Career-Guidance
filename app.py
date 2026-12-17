
import streamlit as st
import pandas as pd
import csv
import math
import os
import random
from datetime import datetime
from collections import Counter

st.set_page_config(
    page_title="AI Career Guidance",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 AI Career Guidance System")
st.write("Discover your career path with AI!")

# Career information
career_info = {
    "Data Scientist": {
        "description": "Analyzes data and discovers useful insights.",
        "skills": {
            "python": 8,
            "mathematics": 8,
            "statistics": 9,
            "communication": 7,
            "problem_solving": 9
        }
    },
    "AI Engineer": {
        "description": "Develops intelligent applications using AI.",
        "skills": {
            "python": 9,
            "mathematics": 8,
            "statistics": 7,
            "communication": 7,
            "problem_solving": 9
        }
    },
    "Machine Learning Engineer": {
        "description": "Builds and improves machine learning models.",
        "skills": {
            "python": 9,
            "mathematics": 8,
            "statistics": 8,
            "communication": 7,
            "problem_solving": 9
        }
    },
    "Business Analyst": {
        "description": "Uses data to support business decisions.",
        "skills": {
            "python": 6,
            "mathematics": 8,
            "statistics": 7,
            "communication": 9,
            "problem_solving": 8
        }
    },
    "Web Developer": {
        "description": "Creates and maintains websites.",
        "skills": {
            "python": 7,
            "mathematics": 6,
            "statistics": 5,
            "communication": 8,
            "problem_solving": 9
        }
    }
}

# Load dataset
try:
    with open(
    "cleaned_dataset.csv",
    "r",
    encoding="utf-8"
) as file:
        reader = csv.DictReader(file)
        data = list(reader)

except FileNotFoundError:
    st.error("cleaned_dataset.csv not found. Run preprocessing.py first.")
    st.stop()

if not data:
    st.error("Dataset is empty. Please check cleaned_dataset.csv.")
    st.stop()

features = [
    "python",
    "mathematics",
    "statistics",
    "communication",
    "problem_solving"
]


# Model Accuracy Evaluation - Pure Python KNN

st.divider()
st.header("📊 6. Model Accuracy Evaluation")

try:
    # Prepare valid dataset records
    evaluation_data = []

    for student in data:
        try:
            row = {
                feature: float(student[feature])
                for feature in features
            }

            career = student["career"].strip()

            if career:
                row["career"] = career
                evaluation_data.append(row)

        except (ValueError, KeyError, TypeError):
            continue

    if len(evaluation_data) < 5:
        st.warning("At least 5 valid records are needed.")

    else:
        # Split dataset: 80% training, 20% testing
        shuffled_data = evaluation_data.copy()

        random.Random(42).shuffle(shuffled_data)

        test_size = max(1, round(len(shuffled_data) * 0.2))

        test_data = shuffled_data[:test_size]
        train_data = shuffled_data[test_size:]
        st.write("Total records:", len(evaluation_data))
        st.write("Training records:", len(train_data))
        st.write("Testing records:", len(test_data))
        st.write(
    "Careers in dataset:",
    sorted(set(row["career"] for row in evaluation_data))
)

        # Pure Python KNN prediction
        def evaluation_predict(student, training_data):

            distances = []

            for record in training_data:

                total = 0

                for feature in features:
                    difference = (
                        student[feature] - record[feature]
                    )

                    total += difference ** 2

                distance_value = math.sqrt(total)

                distances.append((
                    distance_value,
                    record["career"]
                ))

            distances.sort(key=lambda x: x[0])

            k = min(3, len(distances))

            nearest = distances[:k]

            votes = Counter(
                career for distance_value, career in nearest
            )

            return votes.most_common(1)[0][0]

        # Actual and predicted results
        y_test = [row["career"] for row in test_data]

        y_pred = [
            evaluation_predict(row, train_data)
            for row in test_data
        ]

        # Accuracy
        correct = sum(
            actual == predicted
            for actual, predicted in zip(y_test, y_pred)
        )

        accuracy = correct / len(y_test)

        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        # Classification Report
        st.subheader("Precision, Recall and F1-Score")

        labels = sorted(set(y_test) | set(y_pred))

        report = {}

        for label in labels:

            tp = sum(
                actual == label and predicted == label
                for actual, predicted in zip(y_test, y_pred)
            )

            fp = sum(
                actual != label and predicted == label
                for actual, predicted in zip(y_test, y_pred)
            )

            fn = sum(
                actual == label and predicted != label
                for actual, predicted in zip(y_test, y_pred)
            )

            support = sum(
                actual == label for actual in y_test
            )

            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0
            )

            report[label] = {
                "precision": precision,
                "recall": recall,
                "f1-score": f1,
                "support": support
            }

        # Macro and weighted averages
        macro_avg = {}

        for metric in ["precision", "recall", "f1-score"]:
            macro_avg[metric] = sum(
                report[label][metric] for label in labels
            ) / len(labels)

        total_support = len(y_test)

        weighted_avg = {}

        for metric in ["precision", "recall", "f1-score"]:
            weighted_avg[metric] = sum(
                report[label][metric] * report[label]["support"]
                for label in labels
            ) / total_support

        report["macro avg"] = {
            **macro_avg,
            "support": total_support
        }

        report["weighted avg"] = {
            **weighted_avg,
            "support": total_support
        }

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        # Confusion Matrix
        st.subheader("Confusion Matrix")

        cm = []

        for actual_label in labels:

            row = []

            for predicted_label in labels:

                count = sum(
                    actual == actual_label
                    and predicted == predicted_label
                    for actual, predicted in zip(y_test, y_pred)
                )

                row.append(count)

            cm.append(row)

        cm_df = pd.DataFrame(
            cm,
            index=labels,
            columns=labels
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.info(
            "Evaluation uses an 80% training split and "
            "20% testing split. KNN uses 3 nearest neighbors. "
            "Results depend on dataset size, quality and "
            "class distribution. This is a pure Python implementation."
        )

except (ValueError, KeyError, TypeError, ZeroDivisionError) as e:
    st.error(f"Model evaluation error: {e}")
# KNN distance
def distance(student1, student2):
    total = 0

    for feature in features:
        difference = (
            student1[feature] - float(student2[feature])
        )
        total += difference ** 2

    return math.sqrt(total)



# Career prediction
def predict_career(new_student):

    distances = []

    for student in data:
        d = distance(new_student, student)
        distances.append((d, student["career"]))

    distances.sort(key=lambda x: x[0])

    k = min(3, len(distances))
    nearest = distances[:k]

    votes = Counter(
        career for d, career in nearest
    )

    return votes.most_common()



# Student Profile
st.header("👨‍🎓 Student Profile")

student_name = st.text_input("Enter Your Name")

student_email = st.text_input("Enter Your Email")

student_course = st.selectbox(
    "Select Your Course",
    [
        "B.Sc AI & DS",
        "B.Sc Computer Science",
        "BCA",
        "B.Tech",
        "Other"
    ]
)

st.divider()

# Student Skills
st.header("1. Enter Your Skills")

new_student = {}

for feature in features:
    new_student[feature] = st.slider(
        feature.replace("_", " ").title(),
        1, 10, 7
    )


# Prediction
if st.button("Find My Career"):

    if not student_name.strip():

        st.warning("Please enter your name.")

    elif not student_email.strip() or "@" not in student_email or "." not in student_email:

        st.warning("Please enter a valid email address.")

    else:

        try:
            results = predict_career(new_student)

            prediction = results[0][0]

            # Save prediction history
            history_file = "prediction_history.csv"

            file_exists = os.path.exists(history_file)

            with open(
                history_file,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                if not file_exists:
                    writer.writerow([
                        "Date",
                        "Name",
                        "Email",
                        "Course",
                        "Career"
                    ])

                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M"),
                    student_name,
                    student_email,
                    student_course,
                    prediction
                ])

            st.success("Prediction history saved!")

            # Career Results
            st.divider()
            st.header("2. Your Career Results")

            st.success(
                "Your recommended career: " + prediction
            )

            st.subheader("Top 3 Career Matches")

            for career, votes in results:
                st.write(
                    f"{career}: {votes} nearest-neighbor votes"
                )

            st.divider()

            # Career Description
            info = career_info[prediction]

            st.header("3. Career Description")
            st.write(info["description"])

            # Skill Analysis
            st.header("4. Your Skill Analysis")
            st.bar_chart(new_student)

            st.divider()

            # Skill Gap Analysis
            st.header("5. Skills to Improve")

            required = info["skills"]
            improvements = []

            for skill in features:
                current = new_student[skill]
                target = required[skill]

                if current < target:
                    improvements.append(
                        (skill, current, target)
                    )

            if improvements:
                for skill, current, target in improvements:
                    st.warning(
                        f"{skill.title()}: Current {current}/10. "
                        f"Suggested target: {target}/10."
                    )
            else:
                st.success(
                    "Your current scores meet all the "
                    "illustrative skill targets for this career!"
                )

            st.info(
                "This is an educational prototype. "
                "Career requirements are illustrative, "
                "and recommendations depend on our sample dataset."
            )

        except (ValueError, KeyError, TypeError, IndexError) as e:
            st.error(f"Prediction failed. Check your dataset: {e}")


# Prediction History
st.divider()

st.header("📋 Prediction History")

if os.path.exists("prediction_history.csv"):

    try:
        history = pd.read_csv(
    "prediction_history.csv",
    encoding="utf-8"
)

        st.dataframe(
            history,
            use_container_width=True
        )

    except pd.errors.EmptyDataError:
        st.info("No prediction history available yet.")

else:
    st.info("No prediction history available yet.")

st.divider()

st.caption("AI Career Guidance System | Python Project")
