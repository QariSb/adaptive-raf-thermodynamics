# Thermodynamic Selection of Autocatalytic Metabolism

**Adaptive stabilization of proto-metabolic networks via flux–dissipation trade-offs**

This repository accompanies the manuscript:

> **Abdul Basit**  
> *Thermodynamic Selection of Autocatalytic Metabolism via Flux–Dissipation Trade-offs*

We study a minimal **reflexively autocatalytic and food-generated (RAF)** chemical reaction
network evolving as a **thermodynamically exact Markov jump process**, where **energetic
driving is adaptively modulated using reinforcement learning**.

---

## 🔬 Core Idea

- Autocatalytic metabolism is essential to metabolism-first origin-of-life scenarios
- Fixed or open-loop energetic driving fails to stabilize RAFs
- **Adaptive feedback**, constrained by **local detailed balance**, selects
  long-lived nonequilibrium steady states
- Stable metabolism emerges without irreversible chemistry or genetic replication

---

## ⚙️ Model Summary

- Two-species RAF network:  
  `X + Y ⇌ 2X`, `X + Y ⇌ 2Y`
- Exact stochastic thermodynamics (trajectory-level entropy production)
- Energetic driving treated as a **state-dependent control variable**
- Reinforcement Learning (PPO) learns viable feedback protocols
- Selection objective balances:
  - **Autocatalytic flux**
  - **Entropy production**

---

## 📊 Key Results

- Persistent nonequilibrium steady states with bounded dissipation
- Emergence of directional reaction currents despite reversible kinetics
- Collapse onto a **low-dimensional flux–dissipation manifold**
- Co-emergence of:
  - metabolic flux
  - thermodynamic efficiency
  - information flow (state–action mutual information)

---

## 📄 Paper

- 📘 Draft PDF: [`assets/pdf/raf_draft.pdf`](assets/pdf/raf_draft.pdf)

---

## 🌐 Project Website

A GitHub Pages site is available here:

➡️ **https://<your-username>.github.io/adaptive-raf-thermodynamics/**

---

## 🧠 Keywords

Origin of life · Autocatalysis · Nonequilibrium thermodynamics ·  
RAF networks · Reinforcement learning · Metabolism-first

---

## 📜 License

MIT (or update as appropriate)
