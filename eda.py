import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Load ──────────────────────────────────────────────
df = pd.read_csv("netflix_titles.csv")
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())

# ── Clean ─────────────────────────────────────────────
df.dropna(subset=['rating', 'country', 'duration'], inplace=True)
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')
df['year_added'] = df['date_added'].dt.year
df['month_added'] = df['date_added'].dt.month

# Duration: split movies vs shows
df['duration_int'] = df['duration'].str.extract(r'(\d+)').astype(int)

print("\nCleaned shape:", df.shape)
print("\nRatings available:", df['rating'].unique())

# ── Plot 1: Movies vs TV Shows (Pie) ──────────────────
plt.figure(figsize=(6,6))
df['type'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#E50914','#221f1f'],
                                    textprops={'color':'white'})
plt.title('Movies vs TV Shows on Netflix')
plt.ylabel('')
plt.tight_layout()
plt.savefig('plot1_type_split.png')
plt.show()
print("Saved plot1")

# ── Plot 2: Top 10 Countries ──────────────────────────
plt.figure(figsize=(10,5))
top_countries = df['country'].str.split(',').explode().str.strip().value_counts().head(10)
sns.barplot(x=top_countries.values, y=top_countries.index, palette='Reds_r')
plt.title('Top 10 Countries Producing Netflix Content')
plt.xlabel('Number of Titles')
plt.tight_layout()
plt.savefig('plot2_top_countries.png')
plt.show()
print("Saved plot2")

# ── Plot 3: Content added per year (Line) ─────────────
plt.figure(figsize=(10,5))
yearly = df.groupby('year_added')['show_id'].count()
plt.plot(yearly.index, yearly.values, marker='o', color='#E50914', linewidth=2)
plt.fill_between(yearly.index, yearly.values, alpha=0.15, color='#E50914')
plt.title('Netflix Content Added Per Year')
plt.xlabel('Year')
plt.ylabel('Number of Titles')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot3_yearly_content.png')
plt.show()
print("Saved plot3")

# ── Plot 4: Top Ratings ───────────────────────────────
plt.figure(figsize=(10,5))
rating_counts = df['rating'].value_counts().head(10)
sns.barplot(x=rating_counts.index, y=rating_counts.values, palette='rocket')
plt.title('Most Common Content Ratings on Netflix')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('plot4_ratings.png')
plt.show()
print("Saved plot4")

# ── Plot 5: Heatmap — Content by Month & Year ─────────
plt.figure(figsize=(12,5))
heat_data = df.groupby(['year_added','month_added'])['show_id'].count().unstack()
sns.heatmap(heat_data, cmap='Reds', linewidths=0.5)
plt.title('Heatmap: Content Added by Month and Year')
plt.tight_layout()
plt.savefig('plot5_heatmap.png')
plt.show()
print("Saved plot5")

print("\n✅ EDA complete! All 5 plots saved.")