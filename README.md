## Link to W&B plots:  
 - https://wandb.ai/anna-nechytailenko-kyiv-school-of-economics/NER?nw=nwuserannanechytailenko

## Models architecture

| Model Name | Architecture | Hidden Dim | Layers | Embed Dim | Dropout | Bidirectional | Optimizer | Scheduler | Learning Rate | Batch Size | Max Epochs |
|------------|--------------|------------|--------|-----------|---------|---------------|-----------|-----------|---------------|------------|-------------|
| bilstm_adam_cosine | BiLSTM | 256 | 2 | 300 | 0.3 | True | adam | cosine | 0.001 | 32 | 15 |
| bigru_adamw_plateau | BiGRU | 512 | 3 | 300 | 0.4 | True | adamw | reduce_on_plateau | 0.0005 | 16 | 20 |
| lstm_sgd_step | LSTM | 128 | 1 | 200 | 0.2 | False | sgd | step | 0.01 | 64 | 25 |

