import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

def prepare_ids_data(n_qubits=4, n_samples=400, test_size=0.2, random_state=42):
    """
    Simule (ou charge) un dataset IDS, réduit sa dimension vers n_qubits via PCA,
    et met à l'échelle les features dans [-pi, pi] pour l'encodage quantique.
    """
    # 1. Données simulées (remplaçables par pd.read_csv('data/CIC-IDS2017.csv'))
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        random_state=random_state
    )

    # 2. Séparation Train / Test avant PCA (évite le data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 3. Réduction de dimension vers le nombre de qubits disponibles
    pca = PCA(n_components=n_qubits, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # 4. Normalisation stricte dans [-pi, pi] pour les rotations quantiques
    scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_train_scaled = scaler.fit_transform(X_train_pca)
    X_test_scaled = scaler.transform(X_test_pca)

    # 5. Conversion en tenseurs PyTorch
    return (
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(X_test_scaled, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        torch.tensor(y_test, dtype=torch.float32).unsqueeze(1),
    )
