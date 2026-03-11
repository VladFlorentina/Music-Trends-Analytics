import sklearn.utils.validation
import sklearn.utils
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo

# Compatibility fix: remove 'force_all_finite' kwarg unsupported in newer sklearn versions
_original_check_array = sklearn.utils.validation.check_array

def _fixed_check_array(*args, **kwargs):
    kwargs.pop('force_all_finite', None)
    return _original_check_array(*args, **kwargs)

sklearn.utils.validation.check_array = _fixed_check_array
sklearn.utils.check_array = _fixed_check_array

pd.set_option("display.max_columns", None)
np.set_printoptions(suppress=True, precision=4)


# =========================================================
# 1. DATA LOADING AND PREPARATION
# =========================================================
FILE_PATH = os.path.join('data_in', 'Spotify-2000.csv')
print("1. Loading data...")

if not os.path.exists(FILE_PATH):
    print(f"ERROR: file not found at {FILE_PATH}")
    sys.exit(1)

df_raw = pd.read_csv(FILE_PATH)

cols_numerice = [
    'Beats Per Minute (BPM)', 'Energy', 'Danceability',
    'Loudness (dB)', 'Liveness', 'Valence',
    'Acousticness', 'Speechiness'
]

X = df_raw[cols_numerice].copy()

for c in X.columns:
    if X[c].dtype == 'object':
        X[c] = X[c].astype(str).str.replace(',', '.', regex=False)
        X[c] = pd.to_numeric(X[c], errors='coerce')

X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(X.mean(numeric_only=True))

X.index = (df_raw['Title'].astype(str) + " - " + df_raw['Artist'].astype(str)).values
X.index.name = "Song"

scaler = StandardScaler()
X_std = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
n, m = X_std.shape

print("\n2. Running PCA...")
os.makedirs('data_out/ACP', exist_ok=True)
os.makedirs('graphics/ACP', exist_ok=True)


# =========================================================
# 2. PRINCIPAL COMPONENT ANALYSIS (PCA)
# =========================================================

R = np.corrcoef(X_std.values, rowvar=False)
R_df = pd.DataFrame(R, index=cols_numerice, columns=cols_numerice).rename_axis('Variable')

# eigh is used for symmetric matrices (like correlation matrices)
val_proprii, vec_proprii = np.linalg.eigh(R)

idx = np.argsort(val_proprii)[::-1]
alpha = val_proprii[idx].real
vec_proprii = vec_proprii[:, idx].real

C_np = X_std.values @ vec_proprii
C_df = pd.DataFrame(C_np, index=X_std.index, columns=[f'C{i+1}' for i in range(m)]).rename_axis('Song')

R_xc = vec_proprii * np.sqrt(alpha)
R_xc_df = pd.DataFrame(R_xc, index=cols_numerice, columns=[f'C{i+1}' for i in range(m)]).rename_axis('Variable')

Comm = np.cumsum(R_xc**2, axis=1)
Comm_df = pd.DataFrame(Comm, index=cols_numerice, columns=[f'C{i+1}' for i in range(m)]).rename_axis('Variable')

Cosin = R_xc**2
Cosin_df = pd.DataFrame(Cosin, index=cols_numerice, columns=[f'C{i+1}' for i in range(m)]).rename_axis('Variable')

Contrib = (R_xc**2 / alpha) * 100
Contrib_df = pd.DataFrame(Contrib, index=cols_numerice, columns=[f'C{i+1}' for i in range(m)]).rename_axis('Variable')

tabel_varianta = pd.DataFrame({
    'Eigenvalue': alpha,
    'Variance (%)': alpha / np.sum(alpha) * 100,
    'Cumulative Variance (%)': np.cumsum(alpha / np.sum(alpha) * 100)
}, index=[f'C{i+1}' for i in range(m)]).rename_axis('Component')

R_df.to_csv('data_out/ACP/Matrice_Corelatie.csv', float_format='%.6f')
tabel_varianta.to_csv('data_out/ACP/Distributia_Variantei.csv', float_format='%.6f')
C_df.to_csv('data_out/ACP/Scoruri_Componente.csv', float_format='%.6f')
R_xc_df.to_csv('data_out/ACP/Corelatii_Factoriale.csv', float_format='%.6f')
Comm_df.to_csv('data_out/ACP/Comunalitati.csv', float_format='%.6f')
Cosin_df.to_csv('data_out/ACP/Cosinusuri.csv', float_format='%.6f')
Contrib_df.to_csv('data_out/ACP/Contributii.csv', float_format='%.6f')
print("PCA tables saved.")

# Score map colored by release year
plt.figure(figsize=(12, 8))
C_df_plot = C_df.copy()
C_df_plot['Year'] = df_raw['Year'].values
sns.scatterplot(data=C_df_plot, x='C1', y='C2', hue='Year', palette='viridis', alpha=0.7)
plt.title('PCA Score Map - Colored by Release Year')
plt.xlabel('Component 1 (C1)')
plt.ylabel('Component 2 (C2)')
plt.grid(True, alpha=0.3)
plt.legend(title='Release Year', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('graphics/ACP/Harta_Scoruri_An.png', dpi=300)
plt.close()

# Scree Plot - Kaiser criterion: keep components with eigenvalue > 1
plt.figure(figsize=(10, 6))
plt.plot(range(1, m + 1), alpha, 'o-')
plt.axhline(1, color='r', linestyle='--', label='Kaiser (lambda=1)')
plt.xticks(range(1, m + 1))
plt.title('Scree Plot (PCA)')
plt.xlabel('Component')
plt.ylabel('Eigenvalue')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graphics/ACP/Plot_Varianta.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.scatter(C_df['C1'], C_df['C2'], alpha=0.5)
plt.title('PCA Score Plot (C1 vs C2)')
plt.xlabel('Component 1 (C1)')
plt.ylabel('Component 2 (C2)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('graphics/ACP/Plot_Scoruri_C1_C2.png', dpi=300)
plt.close()

# Correlation circle
plt.figure(figsize=(8, 8))
theta = np.linspace(0, 2*np.pi, 200)
plt.plot(np.cos(theta), np.sin(theta), color='gray')
plt.axhline(0, color='k', linestyle='--', linewidth=1)
plt.axvline(0, color='k', linestyle='--', linewidth=1)
for var in cols_numerice:
    x = R_xc_df.loc[var, 'C1']
    y = R_xc_df.loc[var, 'C2']
    plt.arrow(0, 0, x, y, alpha=0.8, head_width=0.03, length_includes_head=True)
    plt.text(x * 1.08, y * 1.08, var, ha='center', va='center')
plt.title('Correlation Circle (PCA)')
plt.xlim(-1.1, 1.1)
plt.ylim(-1.1, 1.1)
plt.gca().set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.savefig('graphics/ACP/Cercul_Corelatiilor.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(R_xc_df, annot=True, center=0, fmt=".2f")
plt.title('Variable-Component Correlations (PCA)')
plt.tight_layout()
plt.savefig('graphics/ACP/Corelograma_Corelatii.png', dpi=300)
plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(Comm_df, annot=True, vmin=0, vmax=1, fmt=".2f")
plt.title('Communalities Heatmap (PCA)')
plt.tight_layout()
plt.savefig('graphics/ACP/Corelograma_Comunalitati.png', dpi=300)
plt.close()

print("PCA charts saved.")


# =========================================================
# 3. FACTOR ANALYSIS
# =========================================================
print("\n3. Running Factor Analysis...")
os.makedirs('data_out/Fact', exist_ok=True)
os.makedirs('graphics/Fact', exist_ok=True)

chi, p_val = calculate_bartlett_sphericity(X_std)
kmo_all, kmo_model = calculate_kmo(X_std)

print(f"Bartlett p-value: {p_val:.6f}")
print(f"KMO index: {kmo_model:.4f}")

if p_val >= 0.05:
    print("WARNING: Bartlett test failed - factor analysis cannot continue.")
    sys.exit(0)

kmo_df = pd.DataFrame({'KMO': kmo_all}, index=cols_numerice).rename_axis('Variable')
kmo_df.to_csv('data_out/Fact/KMO_Variabile.csv', float_format='%.6f')

plt.figure(figsize=(6, 8))
sns.heatmap(kmo_df, annot=True, vmin=0, vmax=1, fmt=".2f")
plt.title(f'KMO Indices (Global: {kmo_model:.3f})')
plt.tight_layout()
plt.savefig('graphics/Fact/Corelograma_KMO.png', dpi=300)
plt.close()

# Number of factors determined by Kaiser criterion (eigenvalue > 1)
nr_factori = int(np.sum(alpha > 1))
print(f"Number of factors (Kaiser criterion): {nr_factori}")

# Model 1: Varimax rotation
fa_rot = FactorAnalyzer(n_factors=nr_factori, rotation='varimax')
fa_rot.fit(X_std)

load_rot = pd.DataFrame(fa_rot.loadings_, index=cols_numerice,
                        columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Variable')
comm_rot = pd.DataFrame(fa_rot.get_communalities(), index=cols_numerice, columns=['Comm']).rename_axis('Variable')
scores_rot = pd.DataFrame(fa_rot.transform(X_std), index=X_std.index,
                          columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Song')
var_rot = pd.DataFrame(np.array(fa_rot.get_factor_variance()),
                       index=['SS Loadings', 'Prop Var', 'Cum Var'],
                       columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Metric')

load_rot.to_csv('data_out/Fact/Loadings_Varimax.csv', float_format='%.6f')
comm_rot.to_csv('data_out/Fact/Comunalitati_Varimax.csv', float_format='%.6f')
scores_rot.to_csv('data_out/Fact/Scoruri_Varimax.csv', float_format='%.6f')
var_rot.to_csv('data_out/Fact/Varianta_Varimax.csv', float_format='%.6f')

plt.figure(figsize=(8, 6))
sns.heatmap(load_rot, annot=True, center=0, fmt=".2f")
plt.title('Factor Loadings (Varimax)')
plt.tight_layout()
plt.savefig('graphics/Fact/Heatmap_Loadings_Varimax.png', dpi=300)
plt.close()

if nr_factori >= 2:
    plt.figure(figsize=(10, 6))
    plt.scatter(scores_rot['F1'], scores_rot['F2'], alpha=0.5)
    plt.title('Factor Scores (Varimax: F1 vs F2)')
    plt.xlabel('F1')
    plt.ylabel('F2')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('graphics/Fact/Plot_Scoruri_Varimax.png', dpi=300)
    plt.close()

# Model 2: No rotation
fa_none = FactorAnalyzer(n_factors=nr_factori, rotation=None)
fa_none.fit(X_std)

load_none = pd.DataFrame(fa_none.loadings_, index=cols_numerice,
                         columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Variable')
comm_none = pd.DataFrame(fa_none.get_communalities(), index=cols_numerice, columns=['Comm']).rename_axis('Variable')
scores_none = pd.DataFrame(fa_none.transform(X_std), index=X_std.index,
                           columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Song')
var_none = pd.DataFrame(np.array(fa_none.get_factor_variance()),
                        index=['SS Loadings', 'Prop Var', 'Cum Var'],
                        columns=[f'F{i+1}' for i in range(nr_factori)]).rename_axis('Metric')

load_none.to_csv('data_out/Fact/Loadings_Nerotit.csv', float_format='%.6f')
comm_none.to_csv('data_out/Fact/Comunalitati_Nerotit.csv', float_format='%.6f')
scores_none.to_csv('data_out/Fact/Scoruri_Nerotit.csv', float_format='%.6f')
var_none.to_csv('data_out/Fact/Varianta_Nerotit.csv', float_format='%.6f')

plt.figure(figsize=(8, 6))
sns.heatmap(load_none, annot=True, center=0, fmt=".2f")
plt.title('Factor Loadings (No Rotation)')
plt.tight_layout()
plt.savefig('graphics/Fact/Heatmap_Loadings_Nerotit.png', dpi=300)
plt.close()

if nr_factori >= 2:
    plt.figure(figsize=(10, 6))
    plt.scatter(scores_none['F1'], scores_none['F2'], alpha=0.5)
    plt.title('Factor Scores (No Rotation: F1 vs F2)')
    plt.xlabel('F1')
    plt.ylabel('F2')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('graphics/Fact/Plot_Scoruri_Nerotit.png', dpi=300)
    plt.close()

plt.figure(figsize=(6, 8))
sns.heatmap(comm_rot, annot=True, vmin=0, vmax=1, fmt=".2f")
plt.title('Communalities Heatmap (Factor Analysis - Varimax)')
plt.tight_layout()
plt.savefig('graphics/Fact/Corelograma_Comunalitati.png', dpi=300)
plt.close()

print("\nAnalysis complete. All results saved.")
