import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import os

# Create outputs folder for IEEE documentation
if not os.path.exists('outputs'):
    os.makedirs('outputs')

class OzonePipeline:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)

    def ingest_data(self):
        """Module 1: Raw CSV Ingestion & KeyError Protection"""
        self.df = pd.read_csv(self.file_path)
        # Automatically find date-related columns
        date_col = [c for c in self.df.columns if 'date' in c.lower() or 'time' in c.lower()][0]
        self.df['hour'] = pd.to_datetime(self.df[date_col]).dt.hour
        print(f"Data Loaded: {len(self.df)} rows.")

    def clean_data(self):
        """Module 2: Pandas Preprocessing"""
        self.df = self.df.dropna(subset=['ozone'])
        self.df = self.df.fillna(0)
        print("Data Cleaning Complete.")

    def run_analytics(self):
        """Module 3: Engineering Stats for Table II"""
        ozone_data = self.df['ozone'].values
        mean_val = np.mean(ozone_data)
        var_val = np.var(ozone_data)
        corr_val = self.df['hour'].corr(self.df['ozone'])
        
        print(f"\n--- Section V Analytics ---")
        print(f"Mean: {mean_val:.2f}")
        print(f"Variance: {var_val:.2f}")
        print(f"Pearson r: {corr_val:.2f}\n")
        return {"mean": mean_val, "variance": var_val, "r": corr_val}

    def train_model(self):
        """Module 4: Machine Learning Core"""
        X = self.df[['hour']]
        y = self.df['ozone']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        print(f"Model Trained. MAE: {mae:.2f}")
        return y_test, y_pred

    def deploy_static_graphs(self, y_test, y_pred):
        """Module 5: IEEE Static Visuals (Minimum 3 Requirement)"""
        sns.set_theme(style="whitegrid")
        
        # 1. Line Plot (Diurnal Flux)
        plt.figure(figsize=(10, 5))
        sns.lineplot(data=self.df, x='hour', y='ozone', color='teal')
        plt.title("Fig 1: Diurnal Ozone Flux Analysis")
        plt.savefig('outputs/fig1_line.png')
        plt.show(block=False)

        # 2. Scatter Plot (Accuracy)
        plt.figure(figsize=(8, 8))
        plt.scatter(y_test, y_pred, alpha=0.1, color='blue')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.title("Fig 2: Prediction Accuracy")
        plt.savefig('outputs/fig2_scatter.png')
        plt.show(block=False)

        # 3. Boxplot (Outliers)
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=self.df, x='hour', y='ozone', palette="viridis")
        plt.title("Fig 3: Hourly Distribution & Outliers")
        plt.savefig('outputs/fig3_boxplot.png')
        plt.show(block=False)

        # 4. Heatmap (Correlation)
        plt.figure(figsize=(6, 5))
        sns.heatmap(self.df[['hour', 'ozone']].corr(), annot=True, cmap='coolwarm')
        plt.title("Fig 4: Pearson Correlation Heatmap")
        plt.savefig('outputs/fig4_heatmap.png')
        plt.show(block=False)

    def generate_animations(self):
        """Module 6: Animated Graphs (Minimum 2 Requirement)"""
        print("Starting animations... (This takes a moment)")
        hourly_avg = self.df.groupby('hour')['ozone'].mean().reset_index()

        # Animation 1: Flux Growth
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_xlim(0, 23); ax.set_ylim(0, hourly_avg['ozone'].max()+10)
        line, = ax.plot([], [], lw=3, color='teal')
        
        def update(frame):
            line.set_data(hourly_avg['hour'][:frame], hourly_avg['ozone'][:frame])
            return line,

        ani1 = FuncAnimation(fig, update, frames=25, blit=True)
        ani1.save('outputs/animation_flux.gif', writer='pillow')
        print("Animation 1 saved.")

        # Animation 2: Distribution Shift
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        def update2(h):
            ax2.clear()
            sns.histplot(self.df[self.df['hour']==h]['ozone'], kde=True, ax=ax2, color='orange')
            ax2.set_title(f"Ozone Density at Hour {h}:00")
            ax2.set_xlim(0, self.df['ozone'].max())
        
        ani2 = FuncAnimation(fig2, update2, frames=range(24))
        ani2.save('outputs/animation_distribution.gif', writer='pillow')
        print("Animation 2 saved.")
        plt.show()

    def run_comparative_analysis(self):
        """Module 7: Comparative Analysis (Rush Hour vs Non-Rush Hour)"""
        # Define Rush Hour as 7 AM to 10 AM and 4 PM to 7 PM
        rush_hours = [7, 8, 9, 10, 16, 17, 18, 19]
        
        rush_data = self.df[self.df['hour'].isin(rush_hours)]['ozone']
        non_rush_data = self.df[~self.df['hour'].isin(rush_hours)]['ozone']
        
        print("\n--- Section VI: Comparative Analysis ---")
        print(f"Rush Hour Mean Ozone: {rush_data.mean():.2f} µg/m³")
        print(f"Non-Rush Hour Mean Ozone: {non_rush_data.mean():.2f} µg/m³")
        
        # Calculate the percentage difference
        diff = ((rush_data.mean() - non_rush_data.mean()) / non_rush_data.mean()) * 100
        print(f"Difference: {diff:.2f}%")
        
        return rush_data, non_rush_data

if __name__ == "__main__":
    # Researcher: Lara Ghaile S. Naval
    pipeline = OzonePipeline('data/AQI Bangladesh.csv')
    pipeline.ingest_data()
    pipeline.clean_data()
    pipeline.run_analytics()
    y_test, y_pred = pipeline.train_model()
    
    # Run all visuals
    pipeline.deploy_static_graphs(y_test, y_pred)
    pipeline.generate_animations()