# 🛡️ Neural-Fuzzy Fraud Sentinel

An advanced, practical fraud detection demonstration leveraging **Temporal Transformers** for deep sequence modeling and **Fuzzy Logic** for interpretable risk assessment.

---

## 🧠 Core Concepts

### 1. Temporal Transformer (Sequence Modeling)
Standard fraud detection often looks at single transactions in isolation. The **Sentinel** uses a **Temporal Transformer** architecture (built in PyTorch) to analyze the *historical sequence* of behaviors.

- **Why Transformers?**: They excel at identifying "long-range dependencies." For example, a small $1.00 transaction at a gas station followed 2 minutes later by a $5,000 electronics purchase is a classic "card testing" pattern that Transformers can spot effortlessly.
- **Attention Mechanism**: The model "attends" to specific past transactions that correlate with the current one, regardless of how far back they occurred in the sequence.
- **Temporal Encoding**: We feed the model not just the amount, but the *time delta* between transactions, allowing it to understand the "velocity" of spend.

### 2. Fuzzy Logic Risk Controller
While Neural Networks are powerful, their output (e.g., `0.87`) is often a "black box." Sentinel uses **Fuzzy Logic** to translate these raw probabilities into human-understandable **Risk Tiers**.

- **Linguistic Variables**: Instead of rigid numbers, we use terms like `Low`, `Medium`, and `High`.
- **Membership Functions**: A score of `0.7` might be "70% High" and "30% Medium." Fuzzy logic handles this overlap gracefully, mimicking human intuition.
- **Rule-Based Inference**: We define expert rules like:
  - *IF (Model Score is High) AND (Velocity is High) THEN (Risk is CRITICAL).*
- **Interpretablity**: This allows a bank teller or security analyst to see *why* a transaction was flagged (e.g., "The AI is suspicious AND the transaction frequency is unusually high").

### 3. Real Transaction Networks (Graph Theory)
Fraud rarely happens in a vacuum. Sentinel visualizes the **Merchant-User Network** using Graph Theory (NetworkX).

- **Nodes**: Represent Users and Merchants.
- **Edges**: Represent the flow of money.
- **Pattern Recognition**: By viewing the network, you can spot "hub-and-spoke" patterns (one merchant hitting many accounts) or "circular transfers" which are hallmarks of money laundering.

### 4. Sentinel Dashboard (Interactive UI)
The project is built in **Streamlit** to provide a "Mission Control" experience.

- **Real-time Simulation**: Test the system's defenses by triggering "Velocity Attacks" or "Large Transfer" patterns.
- **Visual Analytics**: Dynamic Plotly charts show the temporal flow of money, while the Fuzzy Logic view breaks down the "reasoning" behind every alert.

---

## 🛠️ Project Structure

- `Pattern_Recognition_1.py`: The Main Entry point & Streamlit Frontend.
- `fraud_engine.py`: The Hybrid AI Backend (PyTorch Transformer + scikit-fuzzy logic).
- `requirements.txt`: The dependency manifest.
- `venv/`: Your isolated Python environment.

---

## 🚀 Getting Started

1. **Activate Environment**:
   ```powershell
   .\venv\Scripts\activate
   ```
2. **Run the App**:
   ```bash
   streamlit run Pattern_Recognition_1.py
   ```

## 📜 Security Verdicts
- **CLEAR**: Normal behavior, no intervention.
- **ELEVATED**: Minor anomaly, monitor account.
- **ALERT**: Significant deviation, request MFA/Confirmation.
- **CRITICAL**: High-certainty fraud, immediate block.
