# Music-Trends-Analytics

Statistical data analysis project focused on Spotify music trends.  
Implemented in Python using **PCA (Principal Component Analysis)** and **Factor Analysis** to identify underlying patterns in audio features of the top 2000 Spotify songs.

---

## Project Structure

```
Music-Trends-Analytics/
|-- data_in/                  # Input data (CSV)
|   |-- Spotify-2000.csv
|-- data_out/                 # Output tables (CSV)
|   |-- ACP/                  # PCA results
|   |-- Fact/                 # Factor Analysis results
|-- graphics/                 # Generated charts (PNG)
|   |-- ACP/
|   |-- Fact/
|-- main.py                   # Main analysis script
|-- requirements.txt          # Python dependencies
|-- README.md
```

---

## Requirements

- Python 3.9+
- Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

```bash
python main.py
```

The script will automatically create the `data_out/` and `graphics/` folders and populate them with results.

---

## Dataset

The dataset used is `Spotify-2000.csv`, containing the top 2000 songs on Spotify with the following audio features:

| Column | Description |
|---|---|
| Title | Song title |
| Artist | Artist name |
| Year | Release year |
| Beats Per Minute (BPM) | Tempo of the song |
| Energy | Intensity and activity level (0-100) |
| Danceability | How suitable the song is for dancing (0-100) |
| Loudness (dB) | Overall loudness in decibels |
| Liveness | Presence of a live audience (0-100) |
| Valence | Musical positivity (0-100) |
| Acousticness | Amount of acoustic sound (0-100) |
| Speechiness | Presence of spoken words (0-100) |

---

## Analysis

### 1. PCA (Principal Component Analysis)

Performed manually using `numpy`:
- Correlation matrix
- Eigenvalues and eigenvectors
- Component scores
- Factor correlations, communalities, cosines, contributions
- Explained variance table

**Outputs saved to** `data_out/ACP/`:
- `Matrice_Corelatie.csv`
- `Distributia_Variantei.csv`
- `Scoruri_Componente.csv`
- `Corelatii_Factoriale.csv`
- `Comunalitati.csv`
- `Cosinusuri.csv`
- `Contributii.csv`

**Charts saved to** `graphics/ACP/`:
- `Harta_Scoruri_An.png` - Score map colored by release year
- `Plot_Varianta.png` - Scree Plot (Kaiser criterion)
- `Plot_Scoruri_C1_C2.png` - C1 vs C2 scatter plot
- `Cercul_Corelatiilor.png` - Correlation circle
- `Corelograma_Corelatii.png` - Variable-Component correlation heatmap
- `Corelograma_Comunalitati.png` - Communalities heatmap

---

### 2. Factor Analysis

Performed using `factor_analyzer`:
- Validation tests: Bartlett sphericity test + KMO index
- Number of factors selected using the Kaiser criterion (eigenvalue > 1)
- Two models: **Varimax rotation** and **no rotation**

**Outputs saved to** `data_out/Fact/`:
- `KMO_Variabile.csv`
- `Loadings_Varimax.csv`, `Comunalitati_Varimax.csv`, `Scoruri_Varimax.csv`, `Varianta_Varimax.csv`
- `Loadings_Nerotit.csv`, `Comunalitati_Nerotit.csv`, `Scoruri_Nerotit.csv`, `Varianta_Nerotit.csv`

**Charts saved to** `graphics/Fact/`:
- `Corelograma_KMO.png`
- `Heatmap_Loadings_Varimax.png`
- `Plot_Scoruri_Varimax.png`
- `Heatmap_Loadings_Nerotit.png`
- `Plot_Scoruri_Nerotit.png`
- `Corelograma_Comunalitati.png`

---

## License

MIT License
