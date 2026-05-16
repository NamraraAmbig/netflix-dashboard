import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ───────────────────────────────────────
st.set_page_config(
    page_title="Netflix Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e0e0e; }
    h1, h2, h3 { color: #E50914; }
    .metric-card {
        background: #1a1a1a;
        border-left: 4px solid #E50914;
        padding: 16px;
        border-radius: 8px;
        margin: 4px;
    }
    .stSelectbox label, .stSlider label { color: #ffffff; }
</style>
""", unsafe_allow_html=True)

# ── Load Data ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")
    df.dropna(subset=['rating', 'country', 'duration', 'listed_in', 'type'], inplace=True)
    df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
    df['year_added'] = df['date_added'].dt.year
    df['month_added'] = df['date_added'].dt.month
    df['duration_int'] = df['duration'].str.extract(r'(\d+)').astype(int)
    df['country_main'] = df['country'].str.split(',').str[0].str.strip()
    df['genre_main']   = df['listed_in'].str.split(',').str[0].str.strip()
    return df

df = load_data()

# ── Load Model & Encoders ─────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, encoders = load_model()

# ── Sidebar Filters ───────────────────────────────────
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg", width=150)
st.sidebar.title("Filters")

content_type = st.sidebar.multiselect(
    "Content Type",
    options=df['type'].unique(),
    default=df['type'].unique()
)

year_range = st.sidebar.slider(
    "Year Added",
    min_value=int(df['year_added'].min()),
    max_value=int(df['year_added'].max()),
    value=(2015, 2021)
)

top_n_countries = st.sidebar.slider("Top N Countries", 5, 20, 10)

# ── Filter Data ───────────────────────────────────────
filtered = df[
    (df['type'].isin(content_type)) &
    (df['year_added'] >= year_range[0]) &
    (df['year_added'] <= year_range[1])
]

# ══════════════════════════════════════════════════════
# MAIN DASHBOARD
# ══════════════════════════════════════════════════════
st.title("🎬 Netflix Content Dashboard")
st.markdown("Explore Netflix trends and predict content duration using Machine Learning.")

# ── Key Metrics ───────────────────────────────────────
st.subheader("📊 Key Metrics")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Titles", f"{len(filtered):,}")
with col2:
    movies = len(filtered[filtered['type'] == 'Movie'])
    st.metric("Movies", f"{movies:,}")
with col3:
    shows = len(filtered[filtered['type'] == 'TV Show'])
    st.metric("TV Shows", f"{shows:,}")
with col4:
    avg_dur = filtered[filtered['type'] == 'Movie']['duration_int'].mean()
    st.metric("Avg Movie Duration", f"{avg_dur:.0f} min")

st.markdown("---")

# ── Row 1: Two charts side by side ────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🍿 Movies vs TV Shows")
    pie_data = filtered['type'].value_counts().reset_index()
    pie_data.columns = ['type', 'count']
    fig1 = px.pie(pie_data, names='type', values='count',
                  color_discrete_sequence=['#E50914', '#564d4d'],
                  hole=0.4)
    fig1.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("📅 Content Added Per Year")
    yearly = filtered.groupby('year_added')['show_id'].count().reset_index()
    yearly.columns = ['year', 'count']
    fig2 = px.line(yearly, x='year', y='count',
                   markers=True, color_discrete_sequence=['#E50914'])
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                       xaxis=dict(color='white'), yaxis=dict(color='white'))
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Two more charts ────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader(f"🌍 Top {top_n_countries} Countries")
    countries = (filtered['country_main']
                 .value_counts()
                 .head(top_n_countries)
                 .reset_index())
    countries.columns = ['country', 'count']
    fig3 = px.bar(countries, x='count', y='country',
                  orientation='h', color='count',
                  color_continuous_scale='Reds')
    fig3.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white',
                       yaxis=dict(autorange='reversed'))
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("⭐ Content Ratings Distribution")
    ratings = filtered['rating'].value_counts().head(10).reset_index()
    ratings.columns = ['rating', 'count']
    fig4 = px.bar(ratings, x='rating', y='count',
                  color='count', color_continuous_scale='Reds')
    fig4.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
    st.plotly_chart(fig4, use_container_width=True)

# ── Row 3: Heatmap full width ─────────────────────────
st.subheader("🔥 Content Added Heatmap (Month vs Year)")
heat = (filtered.groupby(['year_added', 'month_added'])['show_id']
        .count().reset_index())
heat.columns = ['year', 'month', 'count']
fig5 = px.density_heatmap(heat, x='month', y='year', z='count',
                           color_continuous_scale='Reds',
                           nbinsx=12, nbinsy=10)
fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════
# PREDICTION SECTION 🔥
# ══════════════════════════════════════════════════════
st.title("🤖 Predict Content Duration")
st.markdown("Fill in the details below and the ML model will predict how long the content will be.")

col_a, col_b = st.columns(2)

with col_a:
    input_type    = st.selectbox("Content Type",    encoders['type'].classes_)
    input_rating  = st.selectbox("Content Rating",  encoders['rating'].classes_)
    input_country = st.selectbox("Country",         sorted(encoders['country'].classes_))

with col_b:
    input_genre        = st.selectbox("Genre",        sorted(encoders['genre'].classes_))
    input_release_year = st.slider("Release Year",    1990, 2024, 2020)
    input_year_added   = st.slider("Year Added to Netflix", 2008, 2024, 2021)

# ── Predict Button ────────────────────────────────────
if st.button("🎬 Predict Duration", use_container_width=True):
    try:
        type_enc    = encoders['type'].transform([input_type])[0]
        rating_enc  = encoders['rating'].transform([input_rating])[0]
        country_enc = encoders['country'].transform([input_country])[0]
        genre_enc   = encoders['genre'].transform([input_genre])[0]

        input_data = np.array([[type_enc, rating_enc, country_enc,
                                genre_enc, input_release_year, input_year_added]])

        prediction = model.predict(input_data)[0]

        if input_type == 'Movie':
            st.success(f"🎬 Predicted Duration: **{prediction:.0f} minutes**")
        else:
            st.success(f"📺 Predicted Duration: **{prediction:.0f} season(s)**")

        # Show confidence info
        st.info(f"""
        **Input Summary:**
        - Type: {input_type} | Rating: {input_rating}
        - Country: {input_country} | Genre: {input_genre}
        - Release Year: {input_release_year} | Added: {input_year_added}
        """)

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit + Scikit-learn | Netflix Dataset")