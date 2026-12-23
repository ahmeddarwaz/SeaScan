import random
import numpy as np
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

NOM_DATASET = "jonathan-roberts1/Ships-In-Satellite-Imagery"
CLASSES = {0: "non-navire", 1: "navire"}


def fixer_graine(graine=42):
    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(graine)


def detecter_correspondance_labels(donnees_hf):
    col_label = donnees_hf.features.get("label")
    if col_label is not None and hasattr(col_label, "names") and col_label.names:
        noms = [n.lower() for n in col_label.names]
        correspondance = {}
        for i, nom in enumerate(noms):
            if "no" in nom or "non" in nom:
                correspondance[i] = 0
            elif "ship" in nom or "navire" in nom:
                correspondance[i] = 1
        if len(correspondance) == 2 and set(correspondance.values()) == {0, 1}:
            return correspondance
    # Dans la copie Hugging Face : 0 = navire, 1 = non-navire
    return {0: 1, 1: 0}


def charger_sous_ensemble(nom_dataset=NOM_DATASET, nb_pos=400, nb_neg=1200, graine=42):
    ds = load_dataset(nom_dataset)
    nom_split = "train" if "train" in ds else next(iter(ds.keys()))
    donnees_hf = ds[nom_split]

    correspondance = detecter_correspondance_labels(donnees_hf)
    labels_bruts = np.array(donnees_hf["label"], dtype=np.int64)
    labels_harmonises = np.array([correspondance[int(y)] for y in labels_bruts], dtype=np.int64)

    idx_pos = np.where(labels_harmonises == 1)[0]
    idx_neg = np.where(labels_harmonises == 0)[0]

    rng = np.random.default_rng(graine)
    choix_pos = rng.choice(idx_pos, size=nb_pos, replace=False)
    choix_neg = rng.choice(idx_neg, size=nb_neg, replace=False)

    indices = np.concatenate([choix_pos, choix_neg])
    rng.shuffle(indices)
    labels = labels_harmonises[indices]

    return donnees_hf, indices, labels, correspondance


def decouper_donnees(indices, labels, ratio_train=0.70, ratio_val=0.15, ratio_test=0.15, graine=42):
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices,
        labels,
        test_size=(ratio_val + ratio_test),
        stratify=labels,
        random_state=graine,
    )

    part_test = ratio_test / (ratio_val + ratio_test)
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp,
        y_temp,
        test_size=part_test,
        stratify=y_temp,
        random_state=graine,
    )

    return {
        "train": (idx_train, y_train),
        "val": (idx_val, y_val),
        "test": (idx_test, y_test),
    }


class DatasetNavires(Dataset):
    def __init__(self, donnees_hf, indices, labels, taille=(80, 80)):
        self.donnees_hf = donnees_hf
        self.indices = [int(i) for i in indices]
        self.labels = np.asarray(labels, dtype=np.float32)
        self.taille = taille

    def __len__(self):
        return len(self.indices)

    def obtenir_image_pil(self, position):
        img = self.donnees_hf[self.indices[position]]["image"].convert("RGB")
        if img.size != self.taille:
            img = img.resize(self.taille)
        return img

    def __getitem__(self, position):
        img = self.obtenir_image_pil(position)
        tableau = np.asarray(img, dtype=np.float32) / 255.0
        tenseur = torch.from_numpy(tableau).permute(2, 0, 1)
        label = torch.tensor(self.labels[position], dtype=torch.float32)
        return tenseur, label


def preparer_dataloaders(
    nom_dataset=NOM_DATASET,
    nb_pos=400,
    nb_neg=1200,
    taille_lot=32,
    graine=42,
):
    fixer_graine(graine)
    donnees_hf, indices, labels, correspondance = charger_sous_ensemble(
        nom_dataset=nom_dataset,
        nb_pos=nb_pos,
        nb_neg=nb_neg,
        graine=graine,
    )
    splits = decouper_donnees(indices, labels, graine=graine)

    ds_train = DatasetNavires(donnees_hf, *splits["train"])
    ds_val = DatasetNavires(donnees_hf, *splits["val"])
    ds_test = DatasetNavires(donnees_hf, *splits["test"])

    generateur = torch.Generator().manual_seed(graine)
    loader_train = DataLoader(ds_train, batch_size=taille_lot, shuffle=True, generator=generateur)
    loader_val = DataLoader(ds_val, batch_size=taille_lot, shuffle=False)
    loader_test = DataLoader(ds_test, batch_size=taille_lot, shuffle=False)

    y_train = splits["train"][1]
    n_pos_train = int((y_train == 1).sum())
    n_neg_train = int((y_train == 0).sum())

    infos = {
        "correspondance_labels": correspondance,
        "poids_pos": float(n_neg_train / n_pos_train) if n_pos_train > 0 else 1.0,
        "repartition": {
            nom: {
                "total": len(y),
                "navire": int((y == 1).sum()),
                "non_navire": int((y == 0).sum()),
            }
            for nom, (_, y) in splits.items()
        },
        "datasets": {"train": ds_train, "val": ds_val, "test": ds_test},
    }

    return loader_train, loader_val, loader_test, infos
