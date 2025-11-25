## Link to W&B plots:  
 - https://wandb.ai/anna-nechytailenko-kyiv-school-of-economics/NER?nw=nwuserannanechytailenko

## Baseline Models

| Model Name | Architecture | Hidden Dim | Layers | Embed Dim | Dropout | Bidirectional | Optimizer | Scheduler | Learning Rate | Batch Size | Max Epochs |
|------------|--------------|------------|--------|-----------|---------|---------------|-----------|-----------|---------------|------------|-------------|
| bilstm_adam_cosine | BiLSTM | 256 | 2 | 300 | 0.3 | True | adam | cosine | 0.001 | 32 | 15 |
| bigru_adamw_plateau | BiGRU | 512 | 3 | 300 | 0.4 | True | adamw | reduce_on_plateau | 0.0005 | 16 | 20 |
| lstm_sgd_step | LSTM | 128 | 1 | 200 | 0.2 | False | sgd | step | 0.01 | 64 | 25 |








##  Pre-trained Model with FastText

| Component | Implementation Details | Regularization | Training Schedule | Loss Function | Evaluation Metric |
|-----------|------------------------|----------------|-------------------|---------------|-------------------|
| **Raw Text Input** | RU/UA text, max length: 512 tokens<br>• Preserve original case | • Sequence padding<br>• Dynamic batching | - | - | - |
| **Tokenization** | **Cyrillic-optimized BPE**<br>• Vocabulary: 30K subwords<br>• Train on RU/UA corpora<br>• Case-sensitive | • Min frequency=3<br>• Cyrillic normalization | Fixed during training | - | OOV rate for Slavic location names |
| **Embedding Layer** | **Multilingual FastText**<br>• `cc.ru.300` + `cc.uk.300`<br>• Dimensions: 300<br>• OOV: character n-grams | **Phase 1-2:** Frozen<br>**Phase 3:** Unfrozen with 20x smaller LR<br>• L2 regularization: 1e-5 | **Phase 1:** Frozen<br>**Phase 2:** Frozen<br>**Phase 3:** LR=5e-6 | - | Embedding quality for geographic terms |
| **BiLSTM Encoder** | Stacked BiLSTM<br>• Layer 1: 512 units (1024 output)<br>• Layer 2: 256 units (512 output)<br>• Dropout: 0.3 between layers | • **Variational dropout** (0.3)<br>• **Layer normalization**<br>• **Gradient clipping** (max_norm=3.0)<br>• Recurrent dropout: 0.2 | **Phase 1:** Frozen<br>**Phase 2:** LR=1e-3<br>**Phase 3:** LR=1e-4 | - | Contextual representation quality |
| **Classification Head** | **Dense Layer + Softmax**<br>• 2 output units: `[B-LOC, O]`<br>• No CRF layer<br>• Simple token-level classification | • **Dropout** (0.2) before dense layer<br>• **L2 regularization** (1e-4)<br>• **Label smoothing** (0.05) | **Phase 1:** LR=1e-2<br>**Phase 2:** LR=1e-3<br>**Phase 3:** LR=1e-4 | **Focal Loss**<br>• α=0.25, γ=2.0<br>• Handles class imbalance | Token-level accuracy |
| **Output Processing** | **B-LOC → Character Spans**<br>• Convert token predictions to char offsets<br>• Apply `hard_processing()`<br>• Remove duplicates | • **Span validation**<br>• **Minimum span length** (2 chars)<br>• **Overlap resolution** | - | - | **Primary: comp_metric() F1**<br>Secondary: Precision/Recall |

---

##  Detailed Training Schedule

### **Phase 1: Russian Foundation** (Epochs 1-10)
```python
Frozen: FastText, BiLSTM
Trainable: Classification head only
Learning Rate: 1e-2 (head)
Batch Size: 64
Objective: Learn location patterns in Russian
Expected F1: 80-85%
```

### **Phase 2: Ukrainian Adaptation** (Epochs 11-20)
```python
Frozen: FastText
Trainable: BiLSTM + Classification head
Learning Rate: 1e-3 (BiLSTM), 1e-3 (head)
Batch Size: 48
Objective: Adapt to Ukrainian language patterns
```

### **Phase 3: Competition Optimization** (Epochs 21-30)
```python
Frozen: None
Trainable: Entire model
Learning Rate: 1e-4 (BiLSTM/head), 5e-6 (FastText)
Batch Size: 32
Objective: Maximize comp_metric() F1 score
```


##  Regularization Strategy

| Component | Techniques | Purpose |
|-----------|------------|---------|
| **Overall** | Early stopping (patience=5), Gradient clipping | Prevent overfitting & explosion |
| **Embeddings** | Frozen phases, Very low LR in Phase 3 | Preserve linguistic knowledge |
| **BiLSTM** | Variational dropout, LayerNorm, Recurrent dropout | Stabilize RNN training |
| **Classifier** | Dropout, L2 regularization, Label smoothing | Prevent overconfidence |
| **Data** | Class-weighted sampling, Dynamic padding | Handle "O" tag dominance |

### **1. Metric Alignment**
- **Train with F1 optimization** - not just accuracy
- **Monitor comp_metric()** directly on validation
- **Post-processing matches evaluation** exactly

### **2. Language Handling**
- **Cyrillic BPE** - optimized for Slavic languages
- **Multilingual embeddings** - handle RU/UA transfer
- **Case preservation** during training, lowercase only for evaluation

### **3. Span Processing**
```python
def competition_postprocess(spans, original_text):
    results = []
    for start, end in spans:
        entity_text = original_text[start:end]
        processed = hard_processing(entity_text)
        if len(processed) >= 2:  # Avoid single characters
            results.append(processed)
    return list(set(results))  # Remove duplicates
```

