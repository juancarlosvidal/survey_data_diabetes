# ============================================================================
# CODE TO REMOVE OUTLIERS IN NOTEBOOK
# Copy and paste this code into a cell after loading test_data
# ============================================================================

import numpy as np
import matplotlib.pyplot as plt

def remove_outliers_simple(data_dict, method='iqr', multiplier=1.5, threshold=3.0):
    """
    Remove outliers from test_data.

    Parameters:
    -----------
    data_dict : dict with keys 'x', 'y', 'w', 'z', 'seqn'
    method : 'iqr' or 'zscore'
    multiplier : IQR multiplier (default: 1.5)
    threshold : Z-score threshold (default: 3.0)

    Returns:
    --------
    dict : cleaned data with outlier rows removed.
    """

    x = data_dict['x']
    n_samples, n_features = x.shape

    # Initialize boolean mask: True = keep sample
    mask = np.ones(n_samples, dtype=bool)

    if method == 'iqr':
        # IQR method (Interquartile Range): remove points outside [Q1 - k*IQR, Q3 + k*IQR]
        print(f"🔍 Detecting outliers with IQR method (multiplier={multiplier})...")
        for i in range(n_features):
            feature = x[:, i]
            Q1 = np.percentile(feature, 25)
            Q3 = np.percentile(feature, 75)
            IQR = Q3 - Q1
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            feature_mask = (feature >= lower_bound) & (feature <= upper_bound)
            mask = mask & feature_mask

    elif method == 'zscore':
        # Z-score method: remove points whose absolute Z-score exceeds the threshold
        print(f"🔍 Detecting outliers with Z-score method (threshold={threshold})...")
        for i in range(n_features):
            feature = x[:, i]
            mean = np.mean(feature)
            std = np.std(feature)
            if std > 0:
                z_scores = np.abs((feature - mean) / std)
                feature_mask = z_scores < threshold
                mask = mask & feature_mask

    # Apply mask: keep only non-outlier samples
    cleaned_data = {
        'seqn': data_dict['seqn'][mask],
        'x': data_dict['x'][mask],
        'y': data_dict['y'][mask],
        'w': data_dict['w'][mask],
        'z': data_dict['z'][mask]
    }

    # Compute and print removal statistics
    n_original = len(data_dict['y'])
    n_removed = np.sum(~mask)
    n_remaining = np.sum(mask)
    percentage_removed = 100 * n_removed / n_original

    print("\n" + "=" * 80)
    print("📊 OUTLIER REMOVAL RESULTS")
    print("=" * 80)
    print(f"Original samples:        {n_original:,}")
    print(f"Outliers detected:       {n_removed:,} ({percentage_removed:.2f}%)")
    print(f"Remaining samples:       {n_remaining:,} ({100 - percentage_removed:.2f}%)")
    print("=" * 80)

    # Visualize outlier distribution per feature
    print("\n📈 Generating outlier visualization...")

    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i in range(n_features):
        ax = axes[i]

        # Separate normal points and outliers for each feature
        normal_data = x[mask, i]
        outlier_data = x[~mask, i]

        # Overlapping histograms: normal vs outlier
        ax.hist(normal_data, bins=30, alpha=0.7, label='Normal', color='steelblue')
        if len(outlier_data) > 0:
            ax.hist(outlier_data, bins=30, alpha=0.7, label='Outliers', color='red')

        ax.set_xlabel(f'Feature X{i}')
        ax.set_ylabel('Frequency')
        ax.set_title(f'X{i}: {len(outlier_data)} outliers ({100*len(outlier_data)/len(x):.1f}%)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Hide unused subplot axes
    for i in range(n_features, len(axes)):
        axes[i].axis('off')

    plt.suptitle('Outlier Detection by Feature', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # Compare class distribution before and after removal
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Before removal
    y_before = data_dict['y'].flatten()
    counts_before = [np.sum(y_before == 0), np.sum(y_before == 1)]
    bars1 = axes[0].bar(['No Diabetes', 'Diabetes'], counts_before,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[0].set_title(f'Original (n={len(y_before)})', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars1, counts_before):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(y_before):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # After removal
    y_after = cleaned_data['y'].flatten()
    counts_after = [np.sum(y_after == 0), np.sum(y_after == 1)]
    bars2 = axes[1].bar(['No Diabetes', 'Diabetes'], counts_after,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[1].set_title(f'Without Outliers (n={len(y_after)})', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars2, counts_after):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(y_after):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.suptitle('Class Distribution: Before vs After Outlier Removal', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return cleaned_data

# ============================================================================
# USE ONE OF THESE OPTIONS:
# ============================================================================

# OPTION 1: IQR method (RECOMMENDED - most common in statistics)
# - multiplier=1.5: standard (moderate)
# - multiplier=2.0: less strict (fewer outliers removed)
# - multiplier=1.0: more strict (more outliers removed)
test_data_clean = remove_outliers_simple(test_data, method='iqr', multiplier=1.5)

# OPTION 2: Z-score method
# - threshold=3.0: standard (points outside ±3 standard deviations)
# - threshold=2.5: more strict
# - threshold=4.0: less strict
# test_data_clean = remove_outliers_simple(test_data, method='zscore', threshold=3.0)

# ============================================================================
# Now use test_data_clean instead of test_data
# ============================================================================
print("\n✅ test_data_clean is ready to use")
print("   You can use it instead of test_data to make predictions")
