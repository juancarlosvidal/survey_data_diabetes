# ============================================================================
# CODE TO COMPARE TRAIN_DATA AND TEST_DATA
# Copy and paste this code into a cell in the example_validation.ipynb notebook
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def compare_datasets_quick(train_data, test_data):
    """Quick comparison between train and test datasets: summary stats, feature stats, weight stats, and plots."""

    print("=" * 100)
    print(" " * 35 + "DATASET COMPARISON")
    print("=" * 100)

    # ========================================================================
    # 1. GENERAL SUMMARY
    # ========================================================================
    train_x, train_y = train_data['x'], train_data['y'].flatten()
    test_x, test_y = test_data['x'], test_data['y'].flatten()

    print("\n📋 GENERAL SUMMARY")
    print("-" * 100)
    summary_data = {
        'Metric': ['# Samples', '# Features', 'Class 0 (No Diabetes)',
                    'Class 1 (Diabetes)', '% Diabetes', 'Diabetes/No-Diabetes Ratio'],
        'Train': [
            len(train_y),
            train_x.shape[1],
            int(np.sum(train_y == 0)),
            int(np.sum(train_y == 1)),
            f"{100 * np.sum(train_y == 1) / len(train_y):.2f}%",
            f"{np.sum(train_y == 1) / np.sum(train_y == 0):.4f}"
        ],
        'Test': [
            len(test_y),
            test_x.shape[1],
            int(np.sum(test_y == 0)),
            int(np.sum(test_y == 1)),
            f"{100 * np.sum(test_y == 1) / len(test_y):.2f}%",
            f"{np.sum(test_y == 1) / np.sum(test_y == 0):.4f}"
        ]
    }
    df_summary = pd.DataFrame(summary_data)
    print(df_summary.to_string(index=False))

    # ========================================================================
    # 2. FEATURE STATISTICS (X)
    # ========================================================================
    print("\n\n📊 FEATURE STATISTICS (X)")
    print("-" * 100)

    stats_list = []
    for i in range(train_x.shape[1]):
        stats_list.append({
            'Feature': f'X{i}',
            'Train_Mean': f"{np.mean(train_x[:, i]):.4f}",
            'Test_Mean': f"{np.mean(test_x[:, i]):.4f}",
            'Train_Std': f"{np.std(train_x[:, i]):.4f}",
            'Test_Std': f"{np.std(test_x[:, i]):.4f}",
            'Train_Min': f"{np.min(train_x[:, i]):.4f}",
            'Test_Min': f"{np.min(test_x[:, i]):.4f}",
            'Train_Max': f"{np.max(train_x[:, i]):.4f}",
            'Test_Max': f"{np.max(test_x[:, i]):.4f}",
        })

    df_features = pd.DataFrame(stats_list)
    print(df_features.to_string(index=False))

    # ========================================================================
    # 3. WEIGHT STATISTICS (W)
    # ========================================================================
    print("\n\n⚖️  WEIGHT STATISTICS (W)")
    print("-" * 100)

    train_w, test_w = train_data['w'].flatten(), test_data['w'].flatten()

    weights_data = {
        'Metric': ['Mean', 'Std. Dev.', 'Minimum', 'Maximum', 'Median',
                    'Q25 (25th Percentile)', 'Q75 (75th Percentile)', 'Total Sum'],
        'Train': [
            f"{np.mean(train_w):.4f}",
            f"{np.std(train_w):.4f}",
            f"{np.min(train_w):.4f}",
            f"{np.max(train_w):.4f}",
            f"{np.median(train_w):.4f}",
            f"{np.percentile(train_w, 25):.4f}",
            f"{np.percentile(train_w, 75):.4f}",
            f"{np.sum(train_w):.2f}"
        ],
        'Test': [
            f"{np.mean(test_w):.4f}",
            f"{np.std(test_w):.4f}",
            f"{np.min(test_w):.4f}",
            f"{np.max(test_w):.4f}",
            f"{np.median(test_w):.4f}",
            f"{np.percentile(test_w, 25):.4f}",
            f"{np.percentile(test_w, 75):.4f}",
            f"{np.sum(test_w):.2f}"
        ]
    }
    df_weights = pd.DataFrame(weights_data)
    print(df_weights.to_string(index=False))

    # ========================================================================
    # 4. VISUALIZATIONS
    # ========================================================================
    print("\n\n📈 Generating visualizations...")

    # Configure subplots grid based on number of features
    n_features = train_x.shape[1]
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # Overlapping histograms for each feature
    for i in range(n_features):
        ax = axes[i]
        ax.hist(train_x[:, i], bins=30, alpha=0.6, label='Train', color='steelblue', density=True)
        ax.hist(test_x[:, i], bins=30, alpha=0.6, label='Test', color='coral', density=True)
        ax.set_xlabel(f'Feature X{i}', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.set_title(f'Distribution X{i}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide unused subplot axes
    for i in range(n_features, len(axes)):
        axes[i].axis('off')

    plt.suptitle('Distribution Comparison: Train vs Test', fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.show()

    # Class distribution bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Train class counts
    train_counts = [np.sum(train_y == 0), np.sum(train_y == 1)]
    bars1 = axes[0].bar(['No Diabetes', 'Diabetes'], train_counts,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[0].set_title('Train - Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars1, train_counts):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(train_y):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Test class counts
    test_counts = [np.sum(test_y == 0), np.sum(test_y == 1)]
    bars2 = axes[1].bar(['No Diabetes', 'Diabetes'], test_counts,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[1].set_title('Test - Class Distribution', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars2, test_counts):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(test_y):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.suptitle('Class Distribution Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # Box plots for feature distributions
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    ax[0].boxplot([train_x[:, i] for i in range(n_features)],
                  labels=[f'X{i}' for i in range(n_features)])
    ax[0].set_title('Train - Feature Distribution (Boxplot)', fontsize=14, fontweight='bold')
    ax[0].set_ylabel('Value', fontsize=12)
    ax[0].grid(True, alpha=0.3, axis='y')
    ax[0].tick_params(axis='x', rotation=45)

    ax[1].boxplot([test_x[:, i] for i in range(n_features)],
                  labels=[f'X{i}' for i in range(n_features)])
    ax[1].set_title('Test - Feature Distribution (Boxplot)', fontsize=14, fontweight='bold')
    ax[1].set_ylabel('Value', fontsize=12)
    ax[1].grid(True, alpha=0.3, axis='y')
    ax[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 100)
    print("✅ Comparison complete")
    print("=" * 100)

    return {
        'summary': df_summary,
        'features': df_features,
        'weights': df_weights
    }

# ============================================================================
# RUN COMPARISON
# ============================================================================
results = compare_datasets_quick(train_data, test_data)

# Optional: store individual DataFrames for further analysis
df_summary = results['summary']
df_features = results['features']
df_weights = results['weights']
