import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from skfuzzy import control as ctrl
import skfuzzy as fuzz
import random
from datetime import datetime, timedelta

class TemporalTransformer(nn.Module):
    def __init__(self, input_dim, model_dim, nhead, num_layers):
        super(TemporalTransformer, self).__init__()
        self.embedding = nn.Linear(input_dim, model_dim)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 100, model_dim))
        encoder_layers = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc_out = nn.Sequential(
            nn.Linear(model_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoder[:, :x.size(1), :]
        x = self.transformer_encoder(x)
        x = x[:, -1, :] 
        return self.fc_out(x)

class FuzzyRiskController:
    def __init__(self):
        self.score = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'model_score')
        self.velocity = ctrl.Antecedent(np.arange(0, 11, 1), 'velocity')
        self.risk = ctrl.Consequent(np.arange(0, 101, 1), 'risk_tier')

        self.score['low'] = fuzz.trimf(self.score.universe, [0, 0, 0.4])
        self.score['medium'] = fuzz.trimf(self.score.universe, [0.3, 0.5, 0.7])
        self.score['high'] = fuzz.trimf(self.score.universe, [0.6, 1.0, 1.0])

        self.velocity['stable'] = fuzz.trimf(self.velocity.universe, [0, 0, 4])
        self.velocity['moderate'] = fuzz.trimf(self.velocity.universe, [3, 5, 7])
        self.velocity['high'] = fuzz.trimf(self.velocity.universe, [6, 10, 10])

        self.risk['clear'] = fuzz.trimf(self.risk.universe, [0, 0, 25])
        self.risk['elevated'] = fuzz.trimf(self.risk.universe, [20, 40, 60])
        self.risk['high'] = fuzz.trimf(self.risk.universe, [50, 75, 90])
        self.risk['critical'] = fuzz.trimf(self.risk.universe, [80, 100, 100])

        rule1 = ctrl.Rule(self.score['low'] & self.velocity['stable'], self.risk['clear'])
        rule2 = ctrl.Rule(self.score['medium'] | self.velocity['moderate'], self.risk['elevated'])
        rule3 = ctrl.Rule(self.score['high'], self.risk['high'])
        rule4 = ctrl.Rule(self.score['high'] & self.velocity['high'], self.risk['critical'])

        self.risk_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4])
        self.sim = ctrl.ControlSystemSimulation(self.risk_ctrl)

    def compute_risk(self, model_score, transaction_velocity):
        self.sim.input['model_score'] = model_score
        self.sim.input['velocity'] = transaction_velocity
        self.sim.compute()
        return self.sim.output['risk_tier']

def generate_transaction_sequence(num_tx=10, is_fraud=False):
    base_amount = 50.0
    sequences = []
    
    current_time = datetime.now()
    
    for i in range(num_tx):
        if is_fraud and i > num_tx - 3:
            amount = base_amount * random.uniform(10, 50)
            time_delta = random.uniform(1, 10) # Minutes
        else:
            amount = base_amount * random.uniform(0.5, 2.0)
            time_delta = random.uniform(120, 1440) # Hours/Days
            
        current_time += timedelta(minutes=time_delta)
        sequences.append({
            'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
            'amount': amount,
            'time_delta': time_delta / 1440.0, # Normalized to days
            'merchant_id': random.randint(100, 999)
        })
    
    return sequences

def get_model_prediction(sequence):
    df = pd.DataFrame(sequence)
    avg_amount = df['amount'].mean()
    max_amount = df['amount'].max()
    
    if max_amount > avg_amount * 5:
        return random.uniform(0.7, 0.95)
    return random.uniform(0.05, 0.3)

if __name__ == "__main__":
    # Quick test
    fuzzy = FuzzyRiskController()
    print(f"Low risk: {fuzzy.compute_risk(0.1, 1)}")
    print(f"High risk: {fuzzy.compute_risk(0.8, 8)}")
