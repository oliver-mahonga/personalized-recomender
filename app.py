import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Personalized Learning Recommendation System",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-title {
    font-size: 2.7rem;
    font-weight: 900;
    color: #111827;
    margin-bottom: 0.2rem;
}
.sub-title {
    font-size: 1rem;
    color: #6b7280;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    padding: 18px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 10px 22px rgba(0,0,0,0.16);
}
.course-card {
    background: white;
    border-radius: 20px;
    padding: 18px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.07);
    border: 1px solid #eef2f7;
    margin-bottom: 16px;
}
.badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-right: 8px;
    margin-top: 8px;
}
.subject-badge {
    background: #dbeafe;
    color: #1d4ed8;
}
.level-badge {
    background: #dcfce7;
    color: #166534;
}
.score-badge {
    background: #fef3c7;
    color: #92400e;
}
.explain-box {
    background: #f8fafc;
    border-left: 5px solid #2563eb;
    padding: 16px;
    border-radius: 14px;
    margin-bottom: 16px;
}
.small-note {
    color: #64748b;
    font-size: 0.9rem;
}
.section-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.04);
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# LOAD + CLEAN DATA
# =========================================================
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("UdemyCoursesDataset.csv")
    df.columns = df.columns.str.strip().str.lower()

    # Remove duplicates
    if "course_id" in df.columns:
        df = df.drop_duplicates(subset=["course_id"]).copy()
    else:
        df = df.drop_duplicates().copy()
        df["course_id"] = range(1, len(df) + 1)

    # Ensure required columns exist
    required_cols = {
        "course_title": "Untitled Course",
        "subject": "Unknown",
        "level": "All Levels",
        "num_subscribers": 0,
        "num_reviews": 0,
        "num_lectures": 0,
        "price": 0,
        "content_duration": 0,
        "is_paid": 0,
        "published_timestamp": pd.NaT
    }

    for col, default in required_cols.items():
        if col not in df.columns:
            df[col] = default

    # Fill missing values
    df["course_title"] = df["course_title"].fillna("Untitled Course")
    df["subject"] = df["subject"].fillna("Unknown")
    df["level"] = df["level"].fillna("All Levels")

    # Numeric cleaning
    df["num_subscribers"] = pd.to_numeric(df["num_subscribers"], errors="coerce").fillna(0)
    df["num_reviews"] = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0)
    df["num_lectures"] = pd.to_numeric(df["num_lectures"], errors="coerce").fillna(0)

    # Clean price
    df["price"] = df["price"].astype(str).str.replace("Free", "0", regex=False)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)

    # Clean is_paid
    df["is_paid"] = pd.to_numeric(df["is_paid"], errors="coerce").fillna(0).astype(int)

    # Clean duration
    df["content_duration"] = (
        df["content_duration"]
        .astype(str)
        .str.extract(r'(\d+\.?\d*)')[0]
        .fillna(0)
        .astype(float)
    )

    # Date cleaning
    df["published_timestamp"] = pd.to_datetime(df["published_timestamp"], errors="coerce")
    df["published_year"] = df["published_timestamp"].dt.year.fillna(0).astype(int)

    current_year = pd.Timestamp.now().year
    df["course_age"] = np.where(df["published_year"] > 0, current_year - df["published_year"], 0)

    # Feature Engineering
    df["engagement_score"] = (
        df["num_subscribers"] * 0.6 +
        df["num_reviews"] * 0.3 +
        df["num_lectures"] * 0.1
    )

    scaler = MinMaxScaler()

    df["popularity_score"] = (
        0.55 * scaler.fit_transform(df[["num_subscribers"]])[:, 0] +
        0.25 * scaler.fit_transform(df[["num_reviews"]])[:, 0] +
        0.10 * scaler.fit_transform(df[["num_lectures"]])[:, 0] +
        0.10 * scaler.fit_transform(df[["content_duration"]])[:, 0]
    )

    df["value_score"] = np.where(
        df["price"] > 0,
        (df["num_subscribers"] + df["num_reviews"]) / (df["price"] + 1),
        df["num_subscribers"] + df["num_reviews"]
    )

    df["course_complexity_score"] = (
        0.5 * scaler.fit_transform(df[["num_lectures"]])[:, 0] +
        0.5 * scaler.fit_transform(df[["content_duration"]])[:, 0]
    )

    return df

df = load_and_clean_data()

# =========================================================
# SYNTHETIC STUDENTS + INTERACTIONS
# =========================================================
@st.cache_data
def generate_students_and_interactions(df, n_students=500, random_state=42):
    np.random.seed(random_state)

    subjects = df["subject"].dropna().unique().tolist()
    levels = df["level"].dropna().unique().tolist()

    if not subjects:
        subjects = ["Unknown"]
    if not levels:
        levels = ["All Levels"]

    goals = ["Career Growth", "Skill Improvement", "Academic Success", "Business", "Hobby"]
    engagement_styles = ["Casual", "Consistent", "Intense"]
    budget_types = ["Free", "Paid", "Mixed"]

    students = []
    interactions = []

    for student_id in range(1, n_students + 1):
        preferred_subject = np.random.choice(subjects)
        secondary_subject = np.random.choice([s for s in subjects if s != preferred_subject]) if len(subjects) > 1 else preferred_subject
        learning_level = np.random.choice(levels)
        learning_goal = np.random.choice(goals)
        engagement_style = np.random.choice(engagement_styles, p=[0.3, 0.45, 0.25])
        budget_type = np.random.choice(budget_types, p=[0.25, 0.25, 0.5])

        if engagement_style == "Casual":
            weekly_learning_hours = np.random.randint(2, 6)
            n_interactions = np.random.randint(6, 12)
        elif engagement_style == "Consistent":
            weekly_learning_hours = np.random.randint(6, 12)
            n_interactions = np.random.randint(12, 22)
        else:
            weekly_learning_hours = np.random.randint(12, 25)
            n_interactions = np.random.randint(20, 35)

        students.append({
            "student_id": student_id,
            "preferred_subject": preferred_subject,
            "secondary_subject": secondary_subject,
            "learning_level": learning_level,
            "learning_goal": learning_goal,
            "engagement_style": engagement_style,
            "budget_type": budget_type,
            "weekly_learning_hours": weekly_learning_hours
        })

        # Candidate course pool
        candidate_courses = df[
            (
                (df["subject"] == preferred_subject) |
                (df["subject"] == secondary_subject)
            )
        ].copy()

        if learning_level in df["level"].unique():
            candidate_courses = candidate_courses[
                (candidate_courses["level"] == learning_level) |
                (candidate_courses["level"] == "All Levels")
            ]

        if budget_type == "Free":
            candidate_courses = candidate_courses[candidate_courses["price"] == 0]
        elif budget_type == "Paid":
            candidate_courses = candidate_courses[candidate_courses["price"] > 0]

        if len(candidate_courses) < n_interactions:
            candidate_courses = df.copy()

        sampled_courses = candidate_courses.sample(
            n=min(n_interactions, len(candidate_courses)),
            replace=False
        )

        for _, row in sampled_courses.iterrows():
            course_match = 1 if row["subject"] == preferred_subject else 0.75
            level_match = 1 if row["level"] == learning_level or row["level"] == "All Levels" else 0.6
            price_fit = 1 if (
                (budget_type == "Free" and row["price"] == 0) or
                (budget_type == "Paid" and row["price"] > 0) or
                (budget_type == "Mixed")
            ) else 0.5

            # Simulated watch time
            base_watch = row["content_duration"] * np.random.uniform(0.3, 1.0)
            watch_time_hours = round(base_watch * course_match * level_match, 2)

            # Simulated completion rate
            completion_rate = round(
                min(100, max(5, (
                    30 * course_match +
                    25 * level_match +
                    15 * price_fit +
                    20 * row["popularity_score"] +
                    10 * np.random.rand()
                ))),
                2
            )

            # Simulated rating
            course_rating = round(
                min(5.0, max(1.0, (
                    1.5 +
                    1.2 * course_match +
                    0.8 * level_match +
                    0.5 * row["popularity_score"] +
                    np.random.uniform(0, 1)
                ))),
                1
            )

            interaction_score = round(
                0.4 * (watch_time_hours / (row["content_duration"] + 1)) +
                0.3 * (completion_rate / 100) +
                0.3 * (course_rating / 5),
                3
            )

            interactions.append({
                "student_id": student_id,
                "course_id": row["course_id"],
                "watch_time_hours": watch_time_hours,
                "completion_rate": completion_rate,
                "course_rating": course_rating,
                "interaction_score": interaction_score
            })

    students_df = pd.DataFrame(students)
    interactions_df = pd.DataFrame(interactions)

    return students_df, interactions_df

students_df, interactions_df = generate_students_and_interactions(df)

# =========================================================
# USER-ITEM MATRIX (COLLABORATIVE FILTERING)
# =========================================================
@st.cache_resource
def build_user_cf_model(interactions_df):
    user_item_matrix = interactions_df.pivot_table(
        index="student_id",
        columns="course_id",
        values="course_rating",
        fill_value=0
    )

    sparse_matrix = csr_matrix(user_item_matrix.values)
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(sparse_matrix)

    return user_item_matrix, model

user_item_matrix, user_cf_model = build_user_cf_model(interactions_df)

# =========================================================
# ITEM-ITEM SIMILARITY
# =========================================================
@st.cache_resource
def build_item_similarity(interactions_df):
    item_user_matrix = interactions_df.pivot_table(
        index="course_id",
        columns="student_id",
        values="course_rating",
        fill_value=0
    )

    similarity = cosine_similarity(item_user_matrix)
    item_similarity_df = pd.DataFrame(
        similarity,
        index=item_user_matrix.index,
        columns=item_user_matrix.index
    )

    return item_user_matrix, item_similarity_df

item_user_matrix, item_similarity_df = build_item_similarity(interactions_df)

# =========================================================
# CONTENT-BASED SIMILARITY
# =========================================================
@st.cache_resource
def build_content_similarity(df):
    numeric_features = ["price", "num_subscribers", "num_reviews", "num_lectures", "content_duration", "published_year", "course_complexity_score"]
    categorical_features = ["subject", "level", "is_paid"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    feature_matrix = preprocessor.fit_transform(df)
    similarity_matrix = cosine_similarity(feature_matrix)

    return similarity_matrix

content_similarity_matrix = build_content_similarity(df)

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def get_seen_courses(student_id):
    return set(
        interactions_df[interactions_df["student_id"] == student_id]["course_id"].tolist()
    )

def recommend_user_based_cf(student_id, top_n=10):
    if student_id not in user_item_matrix.index:
        return pd.DataFrame()

    user_idx = list(user_item_matrix.index).index(student_id)

    distances, indices = user_cf_model.kneighbors(
        user_item_matrix.iloc[user_idx, :].values.reshape(1, -1),
        n_neighbors=6
    )

    similar_student_ids = [user_item_matrix.index[i] for i in indices.flatten()[1:]]
    seen_courses = get_seen_courses(student_id)

    similar_interactions = interactions_df[
        interactions_df["student_id"].isin(similar_student_ids)
    ]

    recs = (
        similar_interactions.groupby("course_id")["course_rating"]
        .mean()
        .reset_index()
        .rename(columns={"course_rating": "user_cf_score"})
    )

    recs = recs[~recs["course_id"].isin(seen_courses)]
    recs = recs.merge(df, on="course_id", how="left")
    recs = recs.sort_values("user_cf_score", ascending=False).head(top_n)

    return recs

def recommend_item_based_cf(student_id, top_n=10):
    seen_courses = interactions_df[interactions_df["student_id"] == student_id]["course_id"].tolist()

    if not seen_courses:
        return pd.DataFrame()

    scores = {}

    for course_id in seen_courses:
        if course_id in item_similarity_df.index:
            similar_items = item_similarity_df[course_id].sort_values(ascending=False)[1:15]

            for sim_course_id, sim_score in similar_items.items():
                if sim_course_id not in seen_courses:
                    scores[sim_course_id] = scores.get(sim_course_id, 0) + sim_score

    if not scores:
        return pd.DataFrame()

    recs = pd.DataFrame(scores.items(), columns=["course_id", "item_cf_score"])
    recs = recs.merge(df, on="course_id", how="left")
    recs = recs.sort_values("item_cf_score", ascending=False).head(top_n)

    return recs

def recommend_content_based(student_id, top_n=10):
    seen_courses = interactions_df[interactions_df["student_id"] == student_id]["course_id"].tolist()

    if not seen_courses:
        return pd.DataFrame()

    course_index_map = {cid: idx for idx, cid in enumerate(df["course_id"].tolist())}
    similarity_scores = np.zeros(len(df))

    for cid in seen_courses:
        if cid in course_index_map:
            idx = course_index_map[cid]
            similarity_scores += content_similarity_matrix[idx]

    recs = pd.DataFrame({
        "course_id": df["course_id"],
        "content_score": similarity_scores
    })

    recs = recs[~recs["course_id"].isin(seen_courses)]
    recs = recs.merge(df, on="course_id", how="left")
    recs = recs.sort_values("content_score", ascending=False).head(top_n)

    return recs

def recommend_hybrid(student_id, top_n=10):
    user_cf = recommend_user_based_cf(student_id, top_n=50)
    item_cf = recommend_item_based_cf(student_id, top_n=50)
    content = recommend_content_based(student_id, top_n=50)

    hybrid = df[[
        "course_id", "course_title", "subject", "level", "price",
        "num_subscribers", "num_reviews", "num_lectures",
        "content_duration", "popularity_score"
    ]].copy()

    if not user_cf.empty:
        hybrid = hybrid.merge(user_cf[["course_id", "user_cf_score"]], on="course_id", how="left")
    else:
        hybrid["user_cf_score"] = 0

    if not item_cf.empty:
        hybrid = hybrid.merge(item_cf[["course_id", "item_cf_score"]], on="course_id", how="left")
    else:
        hybrid["item_cf_score"] = 0

    if not content.empty:
        hybrid = hybrid.merge(content[["course_id", "content_score"]], on="course_id", how="left")
    else:
        hybrid["content_score"] = 0

    hybrid["user_cf_score"] = hybrid["user_cf_score"].fillna(0)
    hybrid["item_cf_score"] = hybrid["item_cf_score"].fillna(0)
    hybrid["content_score"] = hybrid["content_score"].fillna(0)

    hybrid["final_score"] = (
        0.40 * hybrid["user_cf_score"] +
        0.30 * hybrid["item_cf_score"] +
        0.20 * hybrid["content_score"] +
        0.10 * hybrid["popularity_score"]
    )

    seen_courses = get_seen_courses(student_id)
    hybrid = hybrid[~hybrid["course_id"].isin(seen_courses)]
    hybrid = hybrid.sort_values("final_score", ascending=False).head(top_n)

    return hybrid

def get_popular_courses(top_n=10, subject_filter=None, level_filter=None):
    temp = df.copy()

    if subject_filter and subject_filter != "All":
        temp = temp[temp["subject"] == subject_filter]

    if level_filter and level_filter != "All":
        temp = temp[temp["level"] == level_filter]

    return temp.sort_values("popularity_score", ascending=False).head(top_n)

def get_similar_courses_by_title(course_title, top_n=5):
    if course_title not in df["course_title"].values:
        return pd.DataFrame()

    idx = df[df["course_title"] == course_title].index[0]
    sim_scores = list(enumerate(content_similarity_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    similar_indices = [i[0] for i in sim_scores]
    result = df.iloc[similar_indices].copy()
    result["similarity_score"] = [round(i[1], 3) for i in sim_scores]
    return result

def render_course_card(row, score_col="final_score"):
    price_text = "Free" if row["price"] == 0 else f"${row['price']:.2f}"
    score_value = row.get(score_col, None)

    st.markdown(f"""
    <div class="course-card">
        <h4 style="margin-bottom:8px;">{row['course_title']}</h4>
        <p style="color:#475569; margin-bottom:8px;">
            {price_text} • {int(row['num_subscribers']):,} subscribers • {int(row['num_reviews']):,} reviews
        </p>
        <span class="badge subject-badge">{row['subject']}</span>
        <span class="badge level-badge">{row['level']}</span>
        {"<span class='badge score-badge'>Score: " + str(round(score_value, 3)) + "</span>" if score_value is not None else ""}
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Personalization Controls")

selected_student = st.sidebar.selectbox(
    "Select Student",
    students_df["student_id"].tolist()
)

subject_options = ["All"] + sorted(df["subject"].dropna().unique().tolist())
level_options = ["All"] + sorted(df["level"].dropna().unique().tolist())

selected_subject = st.sidebar.selectbox("Filter by Subject", subject_options)
selected_level = st.sidebar.selectbox("Filter by Level", level_options)

top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10)

algorithm = st.sidebar.radio(
    "Recommendation Engine",
    ["Hybrid", "User-Based CF", "Item-Based CF", "Content-Based"]
)

# =========================================================
# HEADER
# =========================================================
st.markdown('<div class="main-title">🎓 Personalized Learning Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Using collaborative filtering, synthetic learner behavior, and hybrid recommendation intelligence</div>',
    unsafe_allow_html=True
)

# =========================================================
# METRICS
# =========================================================
m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{len(df):,}</h2>
        <p>Courses</p>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{len(students_df):,}</h2>
        <p>Synthetic Students</p>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{len(interactions_df):,}</h2>
        <p>Learning Interactions</p>
    </div>
    """, unsafe_allow_html=True)

with m4:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{df['subject'].nunique()}</h2>
        <p>Subjects</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# =========================================================
# STUDENT PROFILE + POPULAR COURSES
# =========================================================
left, right = st.columns([1.2, 2])

student_profile = students_df[students_df["student_id"] == selected_student].iloc[0]
student_history = interactions_df[interactions_df["student_id"] == selected_student].merge(df, on="course_id")

with left:
    st.subheader(f"👤 Student Profile #{selected_student}")
    st.write(f"**Preferred Subject:** {student_profile['preferred_subject']}")
    st.write(f"**Secondary Subject:** {student_profile['secondary_subject']}")
    st.write(f"**Learning Level:** {student_profile['learning_level']}")
    st.write(f"**Learning Goal:** {student_profile['learning_goal']}")
    st.write(f"**Engagement Style:** {student_profile['engagement_style']}")
    st.write(f"**Budget Type:** {student_profile['budget_type']}")
    st.write(f"**Weekly Learning Hours:** {student_profile['weekly_learning_hours']}")
    st.write(f"**Enrolled Courses:** {len(student_history)}")

    with st.expander("View student learning history"):
        st.dataframe(
            student_history[[
                "course_title", "subject", "level",
                "watch_time_hours", "completion_rate", "course_rating"
            ]]
            .sort_values("course_rating", ascending=False)
            .reset_index(drop=True),
            use_container_width=True
        )

with right:
    st.subheader("🔥 Top Popular Courses")
    popular_courses = get_popular_courses(top_n=5, subject_filter=selected_subject, level_filter=selected_level)

    for _, row in popular_courses.iterrows():
        render_course_card(row, score_col="popularity_score")

st.markdown("---")

# =========================================================
# RECOMMENDATIONS
# =========================================================
st.subheader("🤖 Personalized Course Recommendations")

if algorithm == "Hybrid":
    recommendations = recommend_hybrid(selected_student, top_n=50)
    score_column = "final_score"
elif algorithm == "User-Based CF":
    recommendations = recommend_user_based_cf(selected_student, top_n=50)
    score_column = "user_cf_score"
elif algorithm == "Item-Based CF":
    recommendations = recommend_item_based_cf(selected_student, top_n=50)
    score_column = "item_cf_score"
else:
    recommendations = recommend_content_based(selected_student, top_n=50)
    score_column = "content_score"

if selected_subject != "All":
    recommendations = recommendations[recommendations["subject"] == selected_subject]

if selected_level != "All":
    recommendations = recommendations[recommendations["level"] == selected_level]

recommendations = recommendations.head(top_n)

if recommendations.empty:
    st.warning("No recommendations found for this student using the selected filters.")
else:
    for _, row in recommendations.iterrows():
        render_course_card(row, score_col=score_column)

st.markdown("---")

# =========================================================
# COURSE SIMILARITY EXPLORER
# =========================================================
st.subheader("📚 Similar Course Explorer")

selected_course_title = st.selectbox(
    "Choose a course to find similar courses",
    sorted(df["course_title"].tolist())
)

similar_courses = get_similar_courses_by_title(selected_course_title, top_n=5)

if not similar_courses.empty:
    for _, row in similar_courses.iterrows():
        render_course_card(row, score_col="similarity_score")

st.markdown("---")

# =========================================================
# ANALYTICS / VISUALIZATION
# =========================================================
st.subheader("📊 Analytics & Visualizations")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Subjects",
    "Levels",
    "Paid vs Free",
    "Top Courses",
    "Reviews vs Subscribers",
    "Student Goals",
    "Completion Rate"
])

with tab1:
    st.markdown("### Course Distribution by Subject")
    subject_counts = df["subject"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    subject_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Number of Courses")
    ax.set_title("Courses by Subject")
    st.pyplot(fig)

with tab2:
    st.markdown("### Course Distribution by Level")
    level_counts = df["level"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    level_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Level")
    ax.set_ylabel("Number of Courses")
    ax.set_title("Courses by Level")
    st.pyplot(fig)

with tab3:
    st.markdown("### Paid vs Free Courses")
    paid_counts = df["is_paid"].map({0: "Free", 1: "Paid"}).value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    paid_counts.plot(kind="pie", autopct="%1.1f%%", ax=ax)
    ax.set_ylabel("")
    ax.set_title("Paid vs Free")
    st.pyplot(fig)

with tab4:
    st.markdown("### Top 10 Most Subscribed Courses")
    top_subscribed = df.sort_values("num_subscribers", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_subscribed["course_title"], top_subscribed["num_subscribers"])
    ax.set_xlabel("Subscribers")
    ax.set_title("Top 10 Most Subscribed Courses")
    ax.invert_yaxis()
    st.pyplot(fig)

with tab5:
    st.markdown("### Reviews vs Subscribers")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["num_reviews"], df["num_subscribers"], alpha=0.6)
    ax.set_xlabel("Number of Reviews")
    ax.set_ylabel("Number of Subscribers")
    ax.set_title("Reviews vs Subscribers")
    st.pyplot(fig)

with tab6:
    st.markdown("### Student Learning Goals")
    goal_counts = students_df["learning_goal"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    goal_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Learning Goal")
    ax.set_ylabel("Number of Students")
    ax.set_title("Synthetic Student Goals")
    st.pyplot(fig)

with tab7:
    st.markdown("### Completion Rate Distribution")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(interactions_df["completion_rate"], bins=20)
    ax.set_xlabel("Completion Rate")
    ax.set_ylabel("Frequency")
    ax.set_title("Student Course Completion Distribution")
    st.pyplot(fig)

st.markdown("---")

# =========================================================
# TABLES
# =========================================================
st.subheader("🧠 Data Tables")

d1, d2, d3, d4 = st.tabs(["Courses", "Students", "Interactions", "User-Item Matrix"])

with d1:
    st.dataframe(df.head(100), use_container_width=True)

with d2:
    st.dataframe(students_df.head(100), use_container_width=True)

with d3:
    st.dataframe(interactions_df.head(100), use_container_width=True)

with d4:
    st.dataframe(user_item_matrix.iloc[:25, :25], use_container_width=True)

st.markdown("---")

# =========================================================
# EXPLAINABILITY
# =========================================================
st.subheader("🧾 Recommendation Explainability")

st.markdown("""
<div class="explain-box">
<b>How this system works:</b><br><br>
<ul>
<li><b>User-Based Collaborative Filtering</b>: recommends courses liked by students with similar learning behavior.</li>
<li><b>Item-Based Collaborative Filtering</b>: recommends courses similar to those a student already engaged with.</li>
<li><b>Content-Based Filtering</b>: recommends courses with similar subject, level, duration, price, and structure.</li>
<li><b>Hybrid Recommendation</b>: combines all three approaches for stronger personalization.</li>
</ul>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="small-note">
<b>Academic Note:</b> The original Udemy dataset does not contain explicit student-course interaction records. 
To support collaborative filtering, this system generates a synthetic student learning environment including preferences, 
watch time, completion rate, and course ratings. This enables the implementation of a valid personalized learning recommendation system.
</div>
""", unsafe_allow_html=True)