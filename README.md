# Fault Detection and Fault-Tolerant Control — Quadrotor UAV

Simulation Python d'une architecture complète de détection de pannes et de commande
tolérante aux fautes (FTC) pour un drone quadrirotor linéarisé autour du vol stationnaire.

**Projet 6 — Loïc Aron & Zach Boko** — ENSEA 2025-2026

---

## Table des matières

1. [Vue d'ensemble](#vue-densemble)
2. [Structure du projet](#structure-du-projet)
3. [Installation](#installation)
4. [Lancer la simulation](#lancer-la-simulation)
5. [Architecture technique](#architecture-technique)
6. [Scénarios simulés](#scénarios-simulés)
7. [Résultats & Figures](#résultats--figures)
8. [Paramètres modifiables](#paramètres-modifiables)

---

## Vue d'ensemble

Ce projet implémente une chaîne complète de **surveillance & reconfiguration** pour un drone quadrirotor.

Le modèle linéarisé 12 états est couplé à un observateur de Kalman continu qui génère un résidu r(t). Ce résidu est analysé par deux détecteurs (seuil fixe pour les pannes actionneurs rapides, test CUSUM pour les dérives lentes). À la détection, une stratégie FTC triple est déclenchée : reconfiguration LQR, feedforward de poussée, et injection du modèle de défaut dans l'observateur.

---

## Structure du projet

```
simulation/
├── simulation_ftc_drone.py        # Script principal (707 lignes)
├── requirements.txt               # Dépendances Python
├── README.md                      # Ce fichier
├── scenario1_partial_motor_loss.png
├── scenario2_complete_motor_failure.png
├── scenario3_sensor_drift.png
├── scenario_comparison.png
└── observer_performance.png
```

---

## Installation

**Prérequis :** Python 3.10 ou supérieur + `pip`

```bash
pip install -r requirements.txt
```

Dépendances : `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`

---

## Lancer la simulation

```bash
python simulation_ftc_drone.py
```

La simulation dure quelques secondes. Les 5 figures sont sauvegardées dans `simulation_plots/`. La console affiche :

```
LQR stable OK
Observer stable OK  eig=[-14.1, -1.0]

  Post-fault residual max:
    S1  rn_max = 0.0938   (threshold = 0.04)
    S2  rn_max = 0.2195   (threshold = 0.04)
    S3  rn_max = 0.1373   (threshold = 0.09)

  Altitude (final):
    S1  FTC   z = 0.999 m
    S1  NoFTC z = 0.095 m
    S2  FTC   z = 1.000 m

  Detection times:
    S1  detected at t = 10.270 s  (delay = 0.270 s)
    S2  detected at t = 10.115 s  (delay = 0.115 s)
    S3  CUSUM     at t = 17.52 s  (delay = 7.52 s)
```

---

## Architecture technique

### Modèle dynamique

Modèle linéarisé **12 états** autour du vol stationnaire (position, angles, vitesses linéaires et angulaires), avec 4 entrées de commande : poussée totale U1 et 3 couples (U2, U3, U4).

### Observateur (Filtre de Kalman, temps continu)

Résolution de l'équation de Riccati duale :

```
A^T S + S A - S C^T Rw^-1 C S + Qw = 0
L = S C^T Rw^-1
```

Stabilité garantie — valeurs propres de (A - LC) dans [-14.1 ; -1.0].

### Détection de pannes

| Type de défaut | Méthode | Seuil |
|----------------|---------|-------|
| Panne actionneur rapide (S1, S2) | Seuil fixe sur la norme du résidu | 0.04 |
| Dérive capteur lente (S3) | Test CUSUM | 0.09 |

### Stratégie FTC triple

Activée après détection (délai `switch_delay = 0.5 s`) :

1. **Reconfiguration LQR** — K vers K_ftc (poids altitude x6, poids dz x4)
2. **Feedforward** — compensation directe de la perte de poussée
3. **Injection du modèle de défaut** dans l'observateur pour annuler le biais

> Sans le feedforward ET l'injection observateur, la reconfiguration seule est
> insuffisante : le drone ne récupère pas z_ref = 1 m.

---

## Scénarios simulés

| Scénario | Défaut injecté | Instant | FTC active |
|----------|---------------|---------|------------|
| S1 | Perte de 60% de l'efficacité du moteur 1 | t = 10 s | Oui |
| S1b | Même défaut — référence sans FTC | t = 10 s | Non |
| S2 | Panne totale du moteur 3 (100% de perte) | t = 10 s | Oui |
| S3 | Dérive du gyromètre de roulis (0.10 rad/s²) | t = 10 s | Non (détection seule) |

---

## Résultats & Figures

### Scénario 1 — Perte partielle moteur 1 (60%)

![Scénario 1 – Perte partielle moteur](scenario1_partial_motor_loss.png)

Comparaison FTC vs sans FTC : altitude maintenue à z = 0.999 m avec FTC, chute à z = 0.095 m sans correction. Délai de détection : 0.27 s.

---

### Scénario 2 — Panne totale du moteur 3

![Scénario 2 – Panne totale moteur](scenario2_complete_motor_failure.png)

La FTC maintient le drone à z = 1.000 m malgré la perte complète d'un moteur. Résidu max = 0.22, détection après 0.115 s.

---

### Scénario 3 — Dérive capteur (gyromètre)

![Scénario 3 – Dérive gyromètre](scenario3_sensor_drift.png)

Le test CUSUM détecte la dérive lente après 7.52 s (t_détection = 17.52 s). La vitesse angulaire mesurée diverge progressivement de la vraie valeur.

---

### Comparaison des scénarios

![Comparaison des scénarios](scenario_comparison.png)

Superposition de l'altitude pour tous les scénarios, délais de détection comparés, et tableau récapitulatif des performances.

---

### Performance de l'observateur

![Performance de l'observateur](observer_performance.png)

Estimation vs état réel sur 6 variables clés (scénario S1). L'observateur converge rapidement et maintient une estimation précise avant et après la panne.

---

## Paramètres modifiables

| Variable | Valeur par défaut | Description |
|----------|-------------------|-------------|
| `LOSS_S1` | 0.60 | Fraction de perte d'efficacité moteur 1 |
| `threshold` | 0.04 (S1/S2), 0.09 (S3) | Seuil de détection résidu |
| `switch_delay` | 0.5 s | Délai entre détection et activation FTC |
| `dt` | 0.005 s | Pas d'intégration (200 Hz) |
| `t_end` | 30 s | Durée totale de simulation |
| `Q_nom` / `Q_ftc` | voir code | Matrices de pondération LQR nominale / FTC |

---

*ENSEA — Projet Commande Tolérante aux Fautes, 2025-2026*
