# ============================================================================
# CÓDIGO PARA REMOVER OUTLIERS EN NOTEBOOK
# Copia y pega este código en una celda después de cargar test_data
# ============================================================================

import numpy as np
import matplotlib.pyplot as plt

def remove_outliers_simple(data_dict, method='iqr', multiplier=1.5, threshold=3.0):
    """
    Remueve outliers del test_data

    Parameters:
    -----------
    data_dict : dict con 'x', 'y', 'w', 'z', 'seqn'
    method : 'iqr' o 'zscore'
    multiplier : para IQR (default: 1.5)
    threshold : para Z-score (default: 3.0)
    """

    x = data_dict['x']
    n_samples, n_features = x.shape

    # Inicializar máscara: True = mantener
    mask = np.ones(n_samples, dtype=bool)

    if method == 'iqr':
        # Método IQR (Interquartile Range)
        print(f"🔍 Detectando outliers con método IQR (multiplier={multiplier})...")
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
        # Método Z-score
        print(f"🔍 Detectando outliers con método Z-score (threshold={threshold})...")
        for i in range(n_features):
            feature = x[:, i]
            mean = np.mean(feature)
            std = np.std(feature)
            if std > 0:
                z_scores = np.abs((feature - mean) / std)
                feature_mask = z_scores < threshold
                mask = mask & feature_mask

    # Aplicar máscara
    cleaned_data = {
        'seqn': data_dict['seqn'][mask],
        'x': data_dict['x'][mask],
        'y': data_dict['y'][mask],
        'w': data_dict['w'][mask],
        'z': data_dict['z'][mask]
    }

    # Estadísticas
    n_original = len(data_dict['y'])
    n_removed = np.sum(~mask)
    n_remaining = np.sum(mask)
    percentage_removed = 100 * n_removed / n_original

    print("\n" + "=" * 80)
    print("📊 RESULTADOS DE LIMPIEZA DE OUTLIERS")
    print("=" * 80)
    print(f"Muestras originales:     {n_original:,}")
    print(f"Outliers detectados:     {n_removed:,} ({percentage_removed:.2f}%)")
    print(f"Muestras restantes:      {n_remaining:,} ({100 - percentage_removed:.2f}%)")
    print("=" * 80)

    # Visualización
    print("\n📈 Generando visualización de outliers...")

    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 4))
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i in range(n_features):
        ax = axes[i]

        # Datos normales y outliers
        normal_data = x[mask, i]
        outlier_data = x[~mask, i]

        # Histogramas
        ax.hist(normal_data, bins=30, alpha=0.7, label='Normal', color='steelblue')
        if len(outlier_data) > 0:
            ax.hist(outlier_data, bins=30, alpha=0.7, label='Outliers', color='red')

        ax.set_xlabel(f'Feature X{i}')
        ax.set_ylabel('Frecuencia')
        ax.set_title(f'X{i}: {len(outlier_data)} outliers ({100*len(outlier_data)/len(x):.1f}%)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Ocultar ejes vacíos
    for i in range(n_features, len(axes)):
        axes[i].axis('off')

    plt.suptitle('Detección de Outliers por Feature', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    # Comparar distribución de clases
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Antes
    y_before = data_dict['y'].flatten()
    counts_before = [np.sum(y_before == 0), np.sum(y_before == 1)]
    bars1 = axes[0].bar(['No Diabetes', 'Diabetes'], counts_before,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[0].set_title(f'Original (n={len(y_before)})', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Cantidad', fontsize=12)
    axes[0].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars1, counts_before):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(y_before):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Después
    y_after = cleaned_data['y'].flatten()
    counts_after = [np.sum(y_after == 0), np.sum(y_after == 1)]
    bars2 = axes[1].bar(['No Diabetes', 'Diabetes'], counts_after,
                        color=['#4CAF50', '#F44336'], alpha=0.8, edgecolor='black')
    axes[1].set_title(f'Sin Outliers (n={len(y_after)})', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Cantidad', fontsize=12)
    axes[1].grid(True, alpha=0.3, axis='y')
    for bar, count in zip(bars2, counts_after):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}\n({100*count/len(y_after):.1f}%)',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.suptitle('Distribución de Clases: Antes vs Después', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return cleaned_data

# ============================================================================
# USAR UNA DE ESTAS OPCIONES:
# ============================================================================

# OPCIÓN 1: Método IQR (RECOMENDADO - Más común en estadística)
# - multiplier=1.5: estándar (moderado)
# - multiplier=2.0: menos estricto (menos outliers removidos)
# - multiplier=1.0: más estricto (más outliers removidos)
test_data_clean = remove_outliers_simple(test_data, method='iqr', multiplier=1.5)

# OPCIÓN 2: Método Z-score
# - threshold=3.0: estándar (datos fuera de ±3 desviaciones estándar)
# - threshold=2.5: más estricto
# - threshold=4.0: menos estricto
# test_data_clean = remove_outliers_simple(test_data, method='zscore', threshold=3.0)

# ============================================================================
# Ahora usa test_data_clean en lugar de test_data
# ============================================================================
print("\n✅ test_data_clean está listo para usar")
print("   Puedes usarlo en lugar de test_data para hacer predicciones")
