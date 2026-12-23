import copy
from pathlib import Path
import torch
import torch.nn as nn


class CNNNavire(nn.Module):
    def __init__(self):
        super().__init__()
        self.couches_conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifieur = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 10 * 10, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        x = self.couches_conv(x)
        return self.classifieur(x).squeeze(1)


def compter_parametres(modele):
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)


def calculer_perte(modele, loader, critere, peripherique):
    modele.eval()
    perte_totale = 0.0
    nb_exemples = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(peripherique)
            labels = labels.to(peripherique)
            sorties = modele(images)
            perte = critere(sorties, labels)
            perte_totale += perte.item() * images.size(0)
            nb_exemples += images.size(0)
    return perte_totale / max(nb_exemples, 1)


def entrainer_modele(
    modele,
    loader_train,
    loader_val,
    nb_epoques=12,
    taux_apprentissage=1e-3,
    poids_pos=3.0,
    patience=3,
    peripherique="cpu",
    chemin_sauvegarde=None,
    afficher=True,
):
    dev = torch.device(peripherique)
    modele.to(dev)

    if poids_pos is not None:
        tenseur_poids = torch.tensor([float(poids_pos)], dtype=torch.float32, device=dev)
        critere = nn.BCEWithLogitsLoss(pos_weight=tenseur_poids)
    else:
        critere = nn.BCEWithLogitsLoss()

    optimiseur = torch.optim.Adam(modele.parameters(), lr=taux_apprentissage)

    historique = {"perte_train": [], "perte_val": []}
    meilleure_perte = float("inf")
    meilleure_epoque = 0
    meilleurs_poids = copy.deepcopy(modele.state_dict())
    sans_amelioration = 0

    for epoque in range(1, nb_epoques + 1):
        modele.train()
        somme_perte = 0.0
        nb_exemples = 0

        for images, labels in loader_train:
            images = images.to(dev)
            labels = labels.to(dev)

            optimiseur.zero_grad()
            sorties = modele(images)
            perte = critere(sorties, labels)
            perte.backward()
            optimiseur.step()

            somme_perte += perte.item() * images.size(0)
            nb_exemples += images.size(0)

        perte_train = somme_perte / max(nb_exemples, 1)
        perte_val = calculer_perte(modele, loader_val, critere, dev)

        historique["perte_train"].append(perte_train)
        historique["perte_val"].append(perte_val)

        if afficher:
            print(f"Epoque {epoque:02d}/{nb_epoques:02d} | perte_train: {perte_train:.4f} | perte_val: {perte_val:.4f}")

        if perte_val < meilleure_perte:
            meilleure_perte = perte_val
            meilleure_epoque = epoque
            meilleurs_poids = copy.deepcopy(modele.state_dict())
            sans_amelioration = 0
        else:
            sans_amelioration += 1
            if sans_amelioration >= patience:
                if afficher:
                    print(f"Arret anticipe a l'epoque {epoque} (meilleure epoque: {meilleure_epoque})")
                break

    modele.load_state_dict(meilleurs_poids)

    if chemin_sauvegarde is not None:
        chemin = Path(chemin_sauvegarde)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        torch.save(modele.state_dict(), chemin)

    return {
        "perte_train": historique["perte_train"],
        "perte_val": historique["perte_val"],
        "meilleure_epoque": meilleure_epoque,
        "meilleure_perte_val": meilleure_perte,
    }
