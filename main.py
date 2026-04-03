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
    df = df.drop_duplicates(subset=["course_id"]).copy()

    # Fill missing values
    df["course_title"] = df["course_title"].fillna("Untitled Course")
    df["subject"] = df["subject"].fillna("Unknown")
    df["level"] = df["level"].fillna("All Levels")
    df["num_subscribers"] = pd.to_numeric(df["num_subscribers"], errors="coerce").fillna(0)
    df["num_reviews"] = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0)
    df["num_lectures"] = pd.to_numeric(df["num_lectures"], errors="coerce").fillna(0)

    # Clean price
    df["price"] = df["price"].astype(str).str.replace("Free", "0", regex=False)
    df["price"] = pd.to_numeric(df["price"], errors="coerce").fillna(0)

    # Convert is_paid to integer
    df["is_paid"] = pd.to_numeric(df["is_paid"], errors="coerce").fillna(0).astype(int)

    # Extract numeric content duration
    df["content_duration"] = (
        df["content_duration"]
        .astype(str)
        .str.extract(r'(\d+\.?\d*)')[0]
        .fillna(0)
        .astype(float)
    )

    # Date conversion
    df["published_timestamp"] = pd.to_datetime(df["published_timestamp"], errors="coerce")
    df["published_year"] = df["published_timestamp"].dt.year.fillna(0).astype(int)

    # Feature Engineering
    df["engagement_score"] = (
        df["num_subscribers"] * 0.6 +
        df["num_reviews"] * 0.3 +
        df["num_lectures"] * 0.1
    )

    # Scaled popularity score
    scaler = MinMaxScaler()
    df["popularity_score"] = (
        0.6 * scaler.fit_transform(df[["num_subscribers"]])[:, 0] +
        0.25 * scaler.fit_transform(df[["num_reviews"]])[:, 0] +
        0.15 * scaler.fit_transform(df[["num_lectures"]])[:, 0]
    )

    return df

df = load_and_clean_data()

# =========================================================
# SYNTHETIC USERS + INTERACTIONS
# =========================================================
@st.cache_data
def generate_synthetic_users_and_interactions(df, n_users=400, random_state=42):
    """
    Since the dataset has no real users, we generate synthetic learners
    with subject and level preferences, then simulate interactions.
    """
    np.random.seed(random_state)

    subjects = df["subject"].dropna().unique().tolist()
    levels = df["level"].dropna().unique().tolist()

    users = []
    interactions = []

    for user_id in range(1, n_users + 1):
        preferred_subject = np.random.choice(subjects)
        preferred_level = np.random.choice(levels)
        learning_intensity = np.random.choice(["Low", "Medium", "High"], p=[0.25, 0.5, 0.25])

        users.append({
            "user_id": user_id,
            "preferred_subject": preferred_subject,
            "preferred_level": preferred_level,
            "learning_intensity": learning_intensity
        })

        if learning_intensity == "Low":
            n_interactions = np.random.randint(5, 10)
        elif learning_intensity == "Medium":
            n_interactions = np.random.randint(10, 18)
        else:
            n_interactions = np.random.randint(18, 28)

        preferred_courses = df[
            (df["subject"] == preferred_subject) &
            (df["level"] == preferred_level)
        ]

        secondary_courses = df[df["subject"] == preferred_subject]
        fallback_courses = df.copy()

        if len(preferred_courses) >= n_interactions:
            selected = preferred_courses.sample(n=n_interactions, replace=False)
        elif len(secondary_courses) >= n_interactions:
            selected = secondary_courses.sample(n=n_interactions, replace=False)
        else:
            selected = fallback_courses.sample(n=min(n_interactions, len(fallback_courses)), replace=False)

        for _, row in selected.iterrows():
            # Implicit interest score converted to rating
            score = (
                0.45 * row["popularity_score"] +
                0.20 * min(row["num_reviews"] / 1000, 1) +
                0.15 * min(row["content_duration"] / 20, 1) +
                0.20 * np.random.rand()
            )

            rating = round(1 + score * 4, 1)
            rating = min(max(rating, 1.0), 5.0)

            interactions.append({
                "user_id": user_id,
                "course_id": row["course_id"],
                "rating": rating
            })

    users_df = pd.DataFrame(users)
    interactions_df = pd.DataFrame(interactions)

    return users_df, interactions_df

users_df, interactions_df = generate_synthetic_users_and_interactions(df)

# =========================================================
# USER-ITEM MATRIX FOR COLLABORATIVE FILTERING
# =========================================================
@st.cache_resource
def build_user_item_cf_model(interactions_df):
    user_item_matrix = interactions_df.pivot_table(
        index="user_id",
        columns="course_id",
        values="rating",
        fill_value=0
    )

    sparse_matrix = csr_matrix(user_item_matrix.values)

    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(sparse_matrix)

    return user_item_matrix, model

user_item_matrix, user_cf_model = build_user_item_cf_model(interactions_df)

# =========================================================
# ITEM-ITEM MATRIX FOR ITEM-BASED CF
# =========================================================
@st.cache_resource
def build_item_item_similarity(interactions_df):
    item_user_matrix = interactions_df.pivot_table(
        index="course_id",
        columns="user_id",
        values="rating",
        fill_value=0
    )

    similarity = cosine_similarity(item_user_matrix)
    item_similarity_df = pd.DataFrame(
        similarity,
        index=item_user_matrix.index,
        columns=item_user_matrix.index
    )

    return item_user_matrix, item_similarity_df

item_user_matrix, item_similarity_df = build_item_item_similarity(interactions_df)

# =========================================================
# CONTENT-BASED FEATURES
# =========================================================
@st.cache_resource
def build_content_similarity(df):
    feature_cols_numeric = ["price", "num_subscribers", "num_reviews", "num_lectures", "content_duration", "published_year"]
    feature_cols_categorical = ["subject", "level", "is_paid"]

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
            ("num", numeric_transformer, feature_cols_numeric),
            ("cat", categorical_transformer, feature_cols_categorical)
        ]
    )

    feature_matrix = preprocessor.fit_transform(df)
    similarity_matrix = cosine_similarity(feature_matrix)

    return similarity_matrix

content_similarity_matrix = build_content_similarity(df)

# =========================================================
# HELPER FUNCTIONS
# =========================================================
def get_user_seen_courses(user_id):
    return set(
        interactions_df[interactions_df["user_id"] == user_id]["course_id"].tolist()
    )

def recommend_user_based_cf(user_id, top_n=10):
    if user_id not in user_item_matrix.index:
        return pd.DataFrame()

    user_idx = list(user_item_matrix.index).index(user_id)

    distances, indices = user_cf_model.kneighbors(
        user_item_matrix.iloc[user_idx, :].values.reshape(1, -1),
        n_neighbors=6
    )

    similar_user_ids = [user_item_matrix.index[i] for i in indices.flatten()[1:]]
    seen_courses = get_user_seen_courses(user_id)

    similar_interactions = interactions_df[
        interactions_df["user_id"].isin(similar_user_ids)
    ]

    recs = (
        similar_interactions.groupby("course_id")["rating"]
        .mean()
        .reset_index()
        .rename(columns={"rating": "user_cf_score"})
    )

    recs = recs[~recs["course_id"].isin(seen_courses)]
    recs = recs.merge(df, on="course_id", how="left")
    recs = recs.sort_values("user_cf_score", ascending=False).head(top_n)

    return recs

def recommend_item_based_cf(user_id, top_n=10):
    seen_courses = interactions_df[interactions_df["user_id"] == user_id]["course_id"].tolist()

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

def recommend_content_based(user_id, top_n=10):
    seen_courses = interactions_df[interactions_df["user_id"] == user_id]["course_id"].tolist()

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

def recommend_hybrid(user_id, top_n=10):
    user_cf = recommend_user_based_cf(user_id, top_n=50)[["course_id", "user_cf_score"]] if not recommend_user_based_cf(user_id, top_n=50).empty else pd.DataFrame(columns=["course_id", "user_cf_score"])
    item_cf = recommend_item_based_cf(user_id, top_n=50)[["course_id", "item_cf_score"]] if not recommend_item_based_cf(user_id, top_n=50).empty else pd.DataFrame(columns=["course_id", "item_cf_score"])
    content = recommend_content_based(user_id, top_n=50)[["course_id", "content_score"]] if not recommend_content_based(user_id, top_n=50).empty else pd.DataFrame(columns=["course_id", "content_score"])

    hybrid = df[["course_id", "course_title", "subject", "level", "price", "num_subscribers", "num_reviews", "num_lectures", "content_duration", "popularity_score"]].copy()

    hybrid = hybrid.merge(user_cf, on="course_id", how="left")
    hybrid = hybrid.merge(item_cf, on="course_id", how="left")
    hybrid = hybrid.merge(content, on="course_id", how="left")

    hybrid["user_cf_score"] = hybrid["user_cf_score"].fillna(0)
    hybrid["item_cf_score"] = hybrid["item_cf_score"].fillna(0)
    hybrid["content_score"] = hybrid["content_score"].fillna(0)

    hybrid["final_score"] = (
        0.40 * hybrid["user_cf_score"] +
        0.30 * hybrid["item_cf_score"] +
        0.20 * hybrid["content_score"] +
        0.10 * hybrid["popularity_score"]
    )

    seen_courses = get_user_seen_courses(user_id)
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

selected_user = st.sidebar.selectbox(
    "Select Student",
    users_df["user_id"].tolist()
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
    '<div class="sub-title">A smart learning recommendation dashboard using collaborative filtering, content similarity, and hybrid personalization</div>',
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
        <h2>{len(users_df):,}</h2>
        <p>Synthetic Learners</p>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown(f"""
    <div class="metric-card">
        <h2>{len(interactions_df):,}</h2>
        <p>Interactions</p>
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
# USER PROFILE + POPULAR COURSES
# =========================================================
left, right = st.columns([1.2, 2])

user_profile = users_df[users_df["user_id"] == selected_user].iloc[0]
seen_courses = interactions_df[interactions_df["user_id"] == selected_user].merge(df, on="course_id")

with left:
    st.subheader(f"👤 Learner Profile #{selected_user}")
    st.write(f"**Preferred Subject:** {user_profile['preferred_subject']}")
    st.write(f"**Preferred Level:** {user_profile['preferred_level']}")
    st.write(f"**Learning Intensity:** {user_profile['learning_intensity']}")
    st.write(f"**Courses Already Interacted With:** {len(seen_courses)}")

    with st.expander("View learner interaction history"):
        st.dataframe(
            seen_courses[["course_title", "subject", "level", "rating"]]
            .sort_values("rating", ascending=False)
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
# RECOMMENDATION SECTION
# =========================================================
st.subheader("🤖 Personalized Recommendations")

if algorithm == "Hybrid":
    recommendations = recommend_hybrid(selected_user, top_n=50)
    score_column = "final_score"
elif algorithm == "User-Based CF":
    recommendations = recommend_user_based_cf(selected_user, top_n=50)
    score_column = "user_cf_score"
elif algorithm == "Item-Based CF":
    recommendations = recommend_item_based_cf(selected_user, top_n=50)
    score_column = "item_cf_score"
else:
    recommendations = recommend_content_based(selected_user, top_n=50)
    score_column = "content_score"

if selected_subject != "All":
    recommendations = recommendations[recommendations["subject"] == selected_subject]

if selected_level != "All":
    recommendations = recommendations[recommendations["level"] == selected_level]

recommendations = recommendations.head(top_n)

if recommendations.empty:
    st.warning("No recommendations found for this learner using the selected filter/algorithm.")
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
# VISUALIZATIONS / EDA
# =========================================================
st.subheader("📊 Data Analysis & Visualizations")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Subjects",
    "Course Levels",
    "Paid vs Free",
    "Subscribers",
    "Reviews vs Subscribers",
    "Price Distribution"
])

with tab1:
    st.markdown("### Top Subjects by Number of Courses")
    subject_counts = df["subject"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    subject_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Number of Courses")
    ax.set_title("Course Distribution by Subject")
    st.pyplot(fig)

with tab2:
    st.markdown("### Course Levels Distribution")
    level_counts = df["level"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))
    level_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Level")
    ax.set_ylabel("Number of Courses")
    ax.set_title("Course Distribution by Level")
    st.pyplot(fig)

with tab3:
    st.markdown("### Paid vs Free Courses")
    paid_counts = df["is_paid"].map({0: "Free", 1: "Paid"}).value_counts()

    fig, ax = plt.subplots(figsize=(6, 6))
    paid_counts.plot(kind="pie", autopct="%1.1f%%", ax=ax)
    ax.set_ylabel("")
    ax.set_title("Paid vs Free Courses")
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
    st.markdown("### Price Distribution")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["price"], bins=30)
    ax.set_xlabel("Price")
    ax.set_ylabel("Frequency")
    ax.set_title("Course Price Distribution")
    st.pyplot(fig)

st.markdown("---")

# =========================================================
# DATA TABLES
# =========================================================
st.subheader("🧠 Model Data Tables")

d1, d2, d3 = st.tabs(["Interactions", "Courses Dataset", "User-Item Matrix"])

with d1:
    st.dataframe(interactions_df.head(100), use_container_width=True)

with d2:
    st.dataframe(df.head(100), use_container_width=True)

with d3:
    st.dataframe(user_item_matrix.iloc[:25, :25], use_container_width=True)

st.markdown("---")

# =========================================================
# EXPLAINABILITY
# =========================================================
st.subheader("🧾 Why This Recommendation Was Generated")

st.markdown("""
<div class="explain-box">
<b>Recommendation Logic:</b><br><br>
This system combines multiple recommendation approaches:
<ul>
<li><b>User-Based Collaborative Filtering</b>: recommends courses liked by learners with similar behavior.</li>
<li><b>Item-Based Collaborative Filtering</b>: recommends courses similar to those already interacted with.</li>
<li><b>Content-Based Filtering</b>: recommends courses with similar metadata such as subject, level, price, and duration.</li>
<li><b>Hybrid Recommendation</b>: combines all approaches to improve personalization and robustness.</li>
</ul>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="small-note">
<b>Important Academic Note:</b> The original Udemy dataset does not contain real user-course interaction data. 
Therefore, synthetic learner profiles and interaction histories were generated to simulate a real personalized recommendation environment.
This makes the system valid for demonstrating collaborative filtering and hybrid recommender design.
</div>
""", unsafe_allow_html=True)