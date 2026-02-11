"""
Exploratory Data Analysis (EDA) Script for Iris Dataset
=======================================================
This script performs comprehensive EDA including:
- Statistical summaries
- Visualizations (distributions, pair plots, correlation heatmap)
- Correlation analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Use absolute paths relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_PATH = PROJECT_ROOT / "Iris.csv"

# Output directory for visualizations
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_data(file_path=None):
    """Load the Iris dataset."""
    if file_path is None:
        file_path = str(DATA_PATH)
    df = pd.read_csv(file_path)
    print(f"Dataset Shape: {df.shape}")
    print(f"\nColumn Names: {df.columns.tolist()}")
    return df

def basic_info(df):
    """Display basic dataset information."""
    print("\n" + "="*60)
    print("BASIC DATASET INFORMATION")
    print("="*60)
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nDuplicated Rows: {df.duplicated().sum()}")

def statistical_summary(df):
    """Generate and save statistical summaries."""
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)
    
    # Numerical features (excluding Id column)
    numerical_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    
    # Basic statistics
    stats = df[numerical_cols].describe()
    print(f"\nDescriptive Statistics:\n{stats}")
    
    # Extended statistics
    extended_stats = df[numerical_cols].agg(['mean', 'median', 'std', 'var', 'min', 'max', 
                                              lambda x: x.quantile(0.25), 
                                              lambda x: x.quantile(0.75),
                                              'skew', 'kurtosis'])
    print(f"\nExtended Statistics:\n{extended_stats}")
    
    # Save statistics to CSV
    stats.to_csv(OUTPUT_DIR / "statistical_summary.csv")
    extended_stats.to_csv(OUTPUT_DIR / "extended_statistics.csv")
    
    return numerical_cols

def class_distribution(df):
    """Analyze and visualize class distribution."""
    print("\n" + "="*60)
    print("CLASS DISTRIBUTION")
    print("="*60)
    
    species_counts = df['Species'].value_counts()
    print(f"\nSpecies Distribution:\n{species_counts}")
    print(f"\nPercentages:\n{species_counts / len(df) * 100}")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar plot
    colors = sns.color_palette("husl", 3)
    axes[0].bar(species_counts.index, species_counts.values, color=colors)
    axes[0].set_title('Species Distribution (Count)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Species', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    for i, v in enumerate(species_counts.values):
        axes[0].text(i, v + 1, str(v), ha='center', fontweight='bold')
    
    # Pie chart
    axes[1].pie(species_counts.values, labels=species_counts.index, autopct='%1.1f%%', 
                colors=colors, explode=[0.02]*3, shadow=True)
    axes[1].set_title('Species Distribution (Percentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return species_counts

def feature_distributions(df, numerical_cols):
    """Create distribution plots for all features."""
    print("\n" + "="*60)
    print("FEATURE DISTRIBUTIONS")
    print("="*60)
    
    # Histogram with KDE for each feature
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = sns.color_palette("husl", 4)
    for idx, col in enumerate(numerical_cols):
        for species in df['Species'].unique():
            subset = df[df['Species'] == species]
            axes[idx].hist(subset[col], bins=15, alpha=0.5, label=species, 
                          density=True, color=colors[idx])
            # Add KDE
            subset[col].plot(kind='density', ax=axes[idx], color=colors[idx])
        
        axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel(col, fontsize=10)
        axes[idx].set_ylabel('Density', fontsize=10)
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Box plots by species
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(numerical_cols):
        sns.boxplot(x='Species', y=col, data=df, ax=axes[idx], palette="husl")
        axes[idx].set_title(f'Box Plot of {col} by Species', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Species', fontsize=10)
        axes[idx].set_ylabel(col, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "boxplots_by_species.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Violin plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(numerical_cols):
        sns.violinplot(x='Species', y=col, data=df, ax=axes[idx], palette="husl")
        axes[idx].set_title(f'Violin Plot of {col} by Species', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Species', fontsize=10)
        axes[idx].set_ylabel(col, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "violinplots_by_species.png", dpi=300, bbox_inches='tight')
    plt.close()

def correlation_analysis(df, numerical_cols):
    """Perform correlation analysis and create heatmap."""
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)
    
    # Correlation matrix
    corr_matrix = df[numerical_cols].corr()
    print(f"\nCorrelation Matrix:\n{corr_matrix}")
    
    # Save correlation matrix
    corr_matrix.to_csv(OUTPUT_DIR / "correlation_matrix.csv")
    
    # Heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
                fmt='.3f', linewidths=0.5, ax=ax, 
                annot_kws={'size': 12}, vmin=-1, vmax=1)
    ax.set_title('Correlation Heatmap of Features', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Pair plot
    print("\nGenerating pairplot (this may take a moment)...")
    pairplot = sns.pairplot(df, hue='Species', palette="husl", diag_kind='kde')
    pairplot.fig.suptitle('Pair Plot of Features by Species', y=1.02, fontsize=14, fontweight='bold')
    plt.savefig(OUTPUT_DIR / "pairplot.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return corr_matrix

def outlier_detection(df, numerical_cols):
    """Detect and report outliers using IQR method."""
    print("\n" + "="*60)
    print("OUTLIER DETECTION (IQR Method)")
    print("="*60)
    
    outlier_summary = {}
    
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_count = len(outliers)
        
        outlier_summary[col] = {
            'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
            'Lower Bound': lower_bound, 'Upper Bound': upper_bound,
            'Outlier Count': outlier_count
        }
        
        print(f"\n{col}:")
        print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
        print(f"  Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")
        print(f"  Outliers: {outlier_count} ({outlier_count/len(df)*100:.2f}%)")
    
    # Save outlier summary
    outlier_df = pd.DataFrame(outlier_summary).T
    outlier_df.to_csv(OUTPUT_DIR / "outlier_summary.csv")
    
    return outlier_summary

def main():
    """Main function to run EDA."""
    print("="*60)
    print("IRIS DATASET EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Load data
    df = load_data(str(DATA_PATH))
    
    # Basic info
    basic_info(df)
    
    # Statistical summary
    numerical_cols = statistical_summary(df)
    
    # Class distribution
    class_distribution(df)
    
    # Feature distributions
    feature_distributions(df, numerical_cols)
    
    # Correlation analysis
    correlation_matrix = correlation_analysis(df, numerical_cols)
    
    # Outlier detection
    outlier_detection(df, numerical_cols)
    
    print("\n" + "="*60)
    print("EDA COMPLETE!")
    print("="*60)
    print(f"\nVisualizations saved to: {OUTPUT_DIR}")
    print("Generated files:")
    print("  - statistical_summary.csv")
    print("  - extended_statistics.csv")
    print("  - correlation_matrix.csv")
    print("  - outlier_summary.csv")
    print("  - class_distribution.png")
    print("  - feature_distributions.png")
    print("  - boxplots_by_species.png")
    print("  - violinplots_by_species.png")
    print("  - correlation_heatmap.png")
    print("  - pairplot.png")

if __name__ == "__main__":
    main()
