import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import joblib
import logging
import json
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import confusion_matrix
import os, sys; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.config import MODELS_DIR

logger = logging.getLogger(__name__)

class SolarFlareDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1, bias=False)
    def forward(self, lstm_out):
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        return torch.sum(attn_weights * lstm_out, dim=1)

class SolarFlareLSTM(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64, num_outputs=4):
        super(SolarFlareLSTM, self).__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden1, batch_first=True, bidirectional=True)
        self.lstm1_dropout = nn.Dropout(0.2)
        self.lstm2 = nn.LSTM(hidden1*2, hidden2, batch_first=True, bidirectional=True)
        self.lstm2_dropout = nn.Dropout(0.2)
        self.attention = Attention(hidden2*2)
        self.fc1 = nn.Linear(hidden2*2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_outputs)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.lstm1_dropout(out)
        out, _ = self.lstm2(out)
        out = self.lstm2_dropout(out)
        context = self.attention(out)
        x = self.relu(self.fc1(context))
        return self.sigmoid(self.fc2(x))

def prepare_splits(df):
    logger.info("Preparing Train/Val/Test splits...")
    if 'time_utc' in df.columns:
        df = df.sort_values('time_utc').reset_index(drop=True)
    elif df.index.name == 'time_utc' or type(df.index) == pd.DatetimeIndex:
        df = df.sort_index()
        
    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)
    
    # We store index positions. Real pipeline would store dates.
    splits = {
        'train_indices': list(range(0, train_end)),
        'val_indices': list(range(train_end, val_end)),
        'test_indices': list(range(val_end, n))
    }
    
    with open(os.path.join(MODELS_DIR, 'split_config.json'), 'w') as f:
        json.dump(splits, f)
        
    logger.info(f"Splits: Train({len(splits['train_indices'])}), Val({len(splits['val_indices'])}), Test({len(splits['test_indices'])})")
    assert len(set(splits['train_indices']).intersection(set(splits['test_indices']))) == 0, "DATA LEAKAGE!"
    return splits

def create_sequences(df, feature_cols, label_cols, seq_length=60):
    data = df[feature_cols].values
    labels = df[label_cols].values
    
    # Pad with zeros at start to preserve early data
    pad_len = seq_length - 1
    padded_data = np.vstack([np.zeros((pad_len, data.shape[1])), data])
    
    X, y = [], []
    for i in range(len(data)):
        X.append(padded_data[i:i+seq_length])
        y.append(labels[i])
    return np.array(X), np.array(y)

def compute_tss(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    return tpr - far, tpr, far

def train_lstm(df_features, seq_length=60):
    logger.info("Training LSTM Forecaster (CPU)...")
    splits = prepare_splits(df_features)
    
    label_cols = ['forecast_label_5', 'forecast_label_10', 'forecast_label_15', 'forecast_label_30']
    feature_cols = [c for c in df_features.columns if c not in label_cols + ['nowcast_label', 'flare_class', 'peak_flux']]
    
    df_clean = df_features.fillna(0) # simplified
    
    X, y = create_sequences(df_clean, feature_cols, label_cols, seq_length=seq_length)
    
    X_train, y_train = X[splits['train_indices']], y[splits['train_indices']]
    X_val, y_val = X[splits['val_indices']], y[splits['val_indices']]
    
    train_loader = DataLoader(SolarFlareDataset(X_train, y_train), batch_size=64, shuffle=False)
    val_loader = DataLoader(SolarFlareDataset(X_val, y_val), batch_size=64, shuffle=False)
    
    device = torch.device('cpu')
    model = SolarFlareLSTM(input_dim=len(feature_cols)).to(device)
    
    pos_weight = torch.tensor([(len(y_train) - y_train[:, i].sum()) / max(1, y_train[:, i].sum()) for i in range(4)]).to(device)
    criterion = nn.BCELoss(reduction='none')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    best_val_tss = -float('inf')
    history = {'train_loss':[], 'val_loss':[], 'val_tss':[]}
    
    for epoch in range(20): # reduced for pipeline testing
        model.train()
        train_loss = 0
        for bX, by in train_loader:
            optimizer.zero_grad()
            out = model(bX)
            loss = (criterion(out, by) * (by * pos_weight + (1 - by))).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss, all_preds, all_true = 0, [], []
        with torch.no_grad():
            for bX, by in val_loader:
                out = model(bX)
                loss = (criterion(out, by) * (by * pos_weight + (1 - by))).mean()
                val_loss += loss.item()
                all_preds.append(out.numpy())
                all_true.append(by.numpy())
                
        all_preds = np.vstack(all_preds)
        all_true = np.vstack(all_true)
        
        # Eval TSS on threshold 0.5 for saving checkpoint
        pred_bin = (all_preds > 0.5).astype(int)
        tss_avg = np.mean([compute_tss(all_true[:, i], pred_bin[:, i])[0] for i in range(4)])
        
        history['train_loss'].append(train_loss/len(train_loader))
        history['val_loss'].append(val_loss/len(val_loader))
        history['val_tss'].append(tss_avg)
        
        if tss_avg > best_val_tss:
            best_val_tss = tss_avg
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'forecaster_lstm_best.pt'))
            
    # Threshold Tuning on Val Set
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'forecaster_lstm_best.pt')))
    model.eval()
    val_preds, val_true = [], []
    with torch.no_grad():
        for bX, by in val_loader:
            val_preds.append(model(bX).numpy())
            val_true.append(by.numpy())
    val_preds = np.vstack(val_preds)
    val_true = np.vstack(val_true)
    
    optimal_thresholds = {}
    for i, horizon in enumerate(['P5', 'P10', 'P15', 'P30']):
        best_t, best_score = 0.5, -1
        for t in np.arange(0.1, 0.95, 0.05):
            tss, _, _ = compute_tss(val_true[:, i], (val_preds[:, i] > t).astype(int))
            if tss > best_score:
                best_score = tss
                best_t = float(t)
        optimal_thresholds[horizon] = best_t
        
    with open(os.path.join(MODELS_DIR, 'lstm_threshold_config.json'), 'w') as f:
        json.dump(optimal_thresholds, f)
        
    pd.DataFrame(history).to_csv(os.path.join(MODELS_DIR, 'lstm_training_log.csv'), index=False)
    
    # Plot to PDF
    pdf_path = os.path.join(MODELS_DIR, 'lstm_training_curves.pdf')
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots()
        ax.plot(history['train_loss'], label='Train Loss')
        ax.plot(history['val_loss'], label='Val Loss')
        ax.legend()
        pdf.savefig(fig)
        plt.close()
        
    return model
