import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ── Load & Clean ──────────────────────────────────────
df = pd.read_csv("netflix_titles.csv")
df.dropna(subset=['rating', 'country', 'duration', 'listed_in', 'type'], inplace=True)
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
df['year_added'] = df['date_added'].dt.year
df['duration_int'] = df['duration'].str.extract(r'(\d+)').astype(int)

# ── Feature Engineering ───────────────────────────────
# We'll predict: duration_int (movie length or seasons)
# Features: type, rating, country, year_added, release_year

df['country_main'] = df['country'].str.split(',').str[0].str.strip()
df['genre_main']   = df['listed_in'].str.split(',').str[0].str.strip()

le_type    = LabelEncoder()
le_rating  = LabelEncoder()
le_country = LabelEncoder()
le_genre   = LabelEncoder()

df['type_enc']    = le_type.fit_transform(df['type'])
df['rating_enc']  = le_rating.fit_transform(df['rating'])
df['country_enc'] = le_country.fit_transform(df['country_main'])
df['genre_enc']   = le_genre.fit_transform(df['genre_main'])

features = ['type_enc', 'rating_enc', 'country_enc',
            'genre_enc', 'release_year', 'year_added']
target   = 'duration_int'

df_model = df[features + [target]].dropna()

X = df_model[features]
y = df_model[target]

# ── Train / Test Split ────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── Model 1: Linear Regression ────────────────────────
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("\n📊 Linear Regression:")
print(f"   MAE : {mean_absolute_error(y_test, y_pred_lr):.2f}")
print(f"   R²  : {r2_score(y_test, y_pred_lr):.4f}")

# ── Model 2: Decision Tree (Bonus) ────────────────────
dt = DecisionTreeRegressor(max_depth=6, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
print("\n🌳 Decision Tree:")
print(f"   MAE : {mean_absolute_error(y_test, y_pred_dt):.2f}")
print(f"   R²  : {r2_score(y_test, y_pred_dt):.4f}")

# ── Model 3: Random Forest (Bonus) ────────────────────
rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("\n🌲 Random Forest:")
print(f"   MAE : {mean_absolute_error(y_test, y_pred_rf):.2f}")
print(f"   R²  : {r2_score(y_test, y_pred_rf):.4f}")

# ── Save encoders + best model ────────────────────────
import pickle

with open('model.pkl', 'wb') as f:
    pickle.dump(rf, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump({
        'type'    : le_type,
        'rating'  : le_rating,
        'country' : le_country,
        'genre'   : le_genre
    }, f)

print("\n✅ Models trained! Best model (Random Forest) saved as model.pkl")