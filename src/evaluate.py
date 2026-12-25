from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .data_preprocessing import CLASSES


def predire_probas(modele, loader, peripherique="cpu"):
    dev = torch.device(peripherique)
    modele.to(dev)
    modele.eval()

    vrais = []
    probas = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(dev)
            sorties = modele(images)
            p = torch.sigmoid(sorties).cpu().numpy()
            probas.append(p)
            vrais.append(labels.numpy().astype(np.int64))

    return np.concatenate(vrais), np.concatenate(probas)


def calculer_metriques(y_vrai, y_pred):
    matrice = confusion_matrix(y_vrai, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_vrai, y_pred)),
        "precision": float(precision_score(y_vrai, y_pred, pos_label=1, zero_division=0)),
        "rappel": float(recall_score(y_vrai, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_vrai, y_pred, pos_label=1, zero_division=0)),
        "matrice_confusion": matrice,
    }


def metriques_baseline_triviale(y_vrai):
    y_pred_trivial = np.zeros_like(y_vrai, dtype=np.int64)
    return calculer_metriques(y_vrai, y_pred_trivial)


def tableau_comparaison(resultats):
    entete = f"{'Modele':<32} | {'Accuracy':>8} | {'Precision':>9} | {'Rappel':>8} | {'F1-score':>8}"
    ligne = "-" * len(entete)
    lignes = [entete, ligne]
    for nom, m in resultats.items():
        lignes.append(
            f"{nom:<32} | {m['accuracy']:>8.4f} | {m['precision']:>9.4f} | {m['rappel']:>8.4f} | {m['f1']:>8.4f}"
        )
    return "\n".join(lignes)


def tracer_courbes_perte(historique, chemin_sauvegarde=None):
    perte_train = historique["perte_train"]
    perte_val = historique["perte_val"]
    epoques = range(1, len(perte_train) + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epoques, perte_train, marker="o", label="Perte entrainement")
    ax.plot(epoques, perte_val, marker="s", label="Perte validation")
    ax.set_title("Courbes de perte")
    ax.set_xlabel("Epoque")
    ax.set_ylabel("Perte BCE")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    if chemin_sauvegarde is not None:
        chemin = Path(chemin_sauvegarde)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin, dpi=150)

    return fig


def tracer_matrice_confusion(matrice, titre="Matrice de confusion", chemin_sauvegarde=None):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(matrice, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    etiquettes = [CLASSES[0], CLASSES[1]]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=etiquettes,
        yticklabels=etiquettes,
        xlabel="Classe predite",
        ylabel="Classe reelle",
        title=titre,
    )

    seuil_couleur = matrice.max() / 2.0 if matrice.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{int(matrice[i, j])}",
                ha="center",
                va="center",
                color="white" if matrice[i, j] > seuil_couleur else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    if chemin_sauvegarde is not None:
        chemin = Path(chemin_sauvegarde)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin, dpi=150)

    return fig


def tracer_erreurs(dataset, y_vrai, y_proba, seuil=0.5, nb_max=6, chemin_sauvegarde=None):
    y_pred = (y_proba >= seuil).astype(np.int64)
    idx_fp = np.where((y_vrai == 0) & (y_pred == 1))[0]
    idx_fn = np.where((y_vrai == 1) & (y_pred == 0))[0]

    fp_tries = idx_fp[np.argsort(-y_proba[idx_fp])]
    fn_tries = idx_fn[np.argsort(y_proba[idx_fn])]

    moitie = nb_max // 2
    selection = list(fp_tries[:moitie]) + list(fn_tries[:moitie])
    reste = [int(i) for i in np.concatenate([fp_tries[moitie:], fn_tries[moitie:]]) if int(i) not in selection]
    selection.extend(reste[: max(0, nb_max - len(selection))])

    if not selection:
        return None, []

    nb_cols = 3 if len(selection) == 6 else min(4, len(selection))
    nb_lignes = int(np.ceil(len(selection) / nb_cols))
    fig, axes = plt.subplots(nb_lignes, nb_cols, figsize=(3.2 * nb_cols, 3.4 * nb_lignes))
    axes_liste = np.atleast_1d(axes).ravel()

    for ax, idx in zip(axes_liste, selection):
        img = dataset.obtenir_image_pil(int(idx))
        ax.imshow(img)
        type_err = "FP" if y_vrai[idx] == 0 else "FN"
        ax.set_title(
            f"{type_err} | Reel: {CLASSES[int(y_vrai[idx])]}\n"
            f"Predit: {CLASSES[int(y_pred[idx])]} (p={y_proba[idx]:.2f})",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes_liste[len(selection) :]:
        ax.axis("off")

    fig.suptitle("Exemples d'erreurs sur le jeu de test", fontsize=12)
    fig.tight_layout()

    if chemin_sauvegarde is not None:
        chemin = Path(chemin_sauvegarde)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin, dpi=150)

    return fig, selection
