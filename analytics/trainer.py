import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

class Trainer:
    def __init__(self, model, lr=0.001, patience=5, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(model.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=2)
        self.patience = patience
        
    def train(self, X_beh_train, X_ctx_train, y_train, X_beh_val, X_ctx_val, y_val, epochs=50, batch_size=32):
        # Convert to Tensor
        train_ds = TensorDataset(
            torch.FloatTensor(X_beh_train), 
            torch.LongTensor(X_ctx_train), 
            torch.LongTensor(y_train)
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        history = []
        
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            
            for xb, xc, yb in train_loader:
                xb, xc, yb = xb.to(self.device), xc.to(self.device), yb.to(self.device)
                
                self.optimizer.zero_grad()
                logits, _, _ = self.model(xb, xc)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                
            avg_loss = total_loss / len(train_loader)
            
            # Validation
            val_metrics = self.evaluate(X_beh_val, X_ctx_val, y_val)
            val_loss = val_metrics['loss']
            
            self.scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_metrics['accuracy']:.4f}")
            
            history.append({
                'epoch': epoch,
                'train_loss': avg_loss,
                'val_loss': val_loss,
                'val_acc': val_metrics['accuracy']
            })
            
            # Early Stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best state?
                # torch.save(self.model.state_dict(), 'best_model.pth') 
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print("Early stopping triggered")
                    break
                    
        return history

    def evaluate(self, X_beh, X_ctx, y):
        self.model.eval()
        X_beh = torch.FloatTensor(X_beh).to(self.device)
        X_ctx = torch.LongTensor(X_ctx).to(self.device)
        y = torch.LongTensor(y).to(self.device)
        
        with torch.no_grad():
            logits, _, _ = self.model(X_beh, X_ctx)
            loss = self.criterion(logits, y).item()
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
        acc = accuracy_score(y.cpu(), preds.cpu())
        f1 = f1_score(y.cpu(), preds.cpu(), average='weighted')
        try:
            auc = roc_auc_score(y.cpu(), probs.cpu()[:, 1])
        except:
            auc = 0.5
            
        return {
            'loss': loss,
            'accuracy': acc,
            'f1': f1,
            'auc': auc,
            'preds': preds.cpu().numpy(),
            'probs': probs.cpu().numpy()
        }
