import numpy as np
import torch

class FeedbackGenerator:
    """
    Generates natural language feedback based on Model Internals (Attention, Gradients, Importance).
    Does NOT use simple if-else thresholds on raw data, but interprets what the MODEL found important.
    """
    
    def __init__(self, feature_names, app_encoder):
        self.feature_names = feature_names
        self.app_encoder = app_encoder # To reverse map app indices
        
    def generate_feedback(self, model, X_beh, X_ctx, y_pred, device='cpu'):
        """
        Analyzes a batch of high-risk sequences to generate global feedback.
        """
        model.eval()
        model.to(device)
        
        # 1. Get Model Internals for positive class predictions (High Risk)
        # We only care about why the model thinks user is 'Excessive'
        risk_indices = np.where(y_pred == 1)[0]
        if len(risk_indices) == 0:
            return ["Your usage pattern appears normal. Keep it up!"]
            
        # Analyze a subset of risk samples (e.g., top 5 confidence or random 10)
        # For simplicity, take first 10 risk samples
        subset_idx = risk_indices[:10]
        
        xb = torch.FloatTensor(X_beh[subset_idx]).to(device)
        xc = torch.LongTensor(X_ctx[subset_idx]).to(device)
        
        with torch.no_grad():
            _, temp_weights, cross_weights = model(xb, xc)
            # temp_weights: [B, Seq] (Attention over time steps)
            # cross_weights: [B, Seq, Seq] (Behavior attending to Apps)
            
        # 2. Analyze Temporal Attention (WHEN)
        avg_temp_attn = temp_weights.mean(dim=0).cpu().numpy() # [Seq]
        peak_step = np.argmax(avg_temp_attn)
        seq_len = len(avg_temp_attn)

        # 3. Analyze Cross-Modal Attention (WHERE - Which App)
        app_attn_scores = cross_weights.sum(dim=1).mean(dim=0).cpu().numpy() # [Seq_App]
        
        high_attention_apps = {}
        batch_cross = cross_weights.cpu().numpy() 
        batch_apps = X_ctx[subset_idx]
        
        for i in range(len(subset_idx)):
            sample_attn = batch_cross[i].sum(axis=0)
            top_pos = np.argsort(sample_attn)[-3:]
            for pos in top_pos:
                app_idx = batch_apps[i, pos]
                app_name = self.app_encoder.inverse_transform([app_idx])[0]
                if app_name not in high_attention_apps:
                    high_attention_apps[app_name] = 0.0
                high_attention_apps[app_name] += sample_attn[pos]
                
        sorted_apps = sorted(high_attention_apps.items(), key=lambda x: x[1], reverse=True)[:2]
        
        # 4. Analyze Feature Influence (WHY - Which Behavior) using Input * Gradients
        # We want to know: Did 'scroll_count' or 'night_usage' drive the risk?
        # We take the gradient of the Logits for Class 1 w.r.t X_beh
        
        # We need a new forward pass that requires grad
        xb_grad = xb.clone().detach().requires_grad_(True)
        xc_fixed = xc.clone().detach()
        
        # Forward pass on subset
        logits, _, _ = model(xb_grad, xc_fixed)
        score = logits[:, 1].sum() # Sum of "Excessive" class scores
        
        # Backward pass
        model.zero_grad()
        score.backward()
        
        # Input * Gradient (Saliency)
        # xb_grad.grad is [B, Seq, Feats]
        grads = xb_grad.grad.cpu().numpy()
        inputs = xb.cpu().numpy()
        importances = grads * inputs # Element-wise
        
        # Aggregate importance across batch and steps
        # [B, Seq, Feats] -> [Feats]
        feat_imp_scores = np.mean(np.abs(importances), axis=(0, 1))
        
        # Map back to feature names
        top_feat_idx = np.argmax(feat_imp_scores)
        dominant_feature = self.feature_names[top_feat_idx]
        
        # Strategies based on what the model found most reliable for prediction
        strategy_map = {
            'scroll_intensity': "The model detected high-velocity interactions indicative of 'doomscrolling'.",
            'roll_night_ratio': "The neural network weighted late-night patterns heavily in its risk assessment.",
            'gap_variance': "The model identified irregular usage gaps as a key predictor of compulsive checking.",
            'burst_score': "The system flagged 'bursty', rapid-fire session initiation patterns.",
            'session_freq': "High frequency of app-switching was the primary feature driving the model's decision."
        }
        
        behavioral_insight = strategy_map.get(dominant_feature, f"The model identified '{dominant_feature}' as the critical risk factor.")

        # 5. Construct Narrative
        feedback = [
            "**Model-Driven Diagnosis**",
            f"The HBT-TA Network identified a high-risk pattern driven by **{dominant_feature}** within **{sorted_apps[0][0]}** sessions.",
            f"- **Behavioral Trigger**: {behavioral_insight}",
            f"- **Context**: Analysis shows this behavior peaks during {'recent' if peak_step > seq_len*0.7 else 'consistent'} windows.",
            "**AI Recommendation**",
            f"Since the model's optimization surface is sensitive to {dominant_feature}, reducing this specific metric will have the highest impact on lowering your addiction probability score."
        ]
        
        return feedback
