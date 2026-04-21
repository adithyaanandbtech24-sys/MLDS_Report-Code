# Fake News Detection System Using CNN and Attention Mechanism

## Abstract
This project implements a hybrid deep learning model for fake news detection. Misinformation is a significant challenge in the digital age, and traditional methods often struggle with complex semantic relationships. Our architecture combines **Convolutional Neural Networks (CNN)** for spatial feature extraction and a **Multi-Head Attention** mechanism to capture long-range dependencies and contextual importance. This hybrid approach enables high-accuracy classification of news articles into 'Real' or 'Fake' categories.

## Model Architecture
The system utilizes a multi-branch neural network:
1.  **Text Branch**:
    *   Embedding Layer (10,000 words vocabulary)
    *   Conv1D Layer for local feature maps
    *   Bidirectional LSTM for temporal context
    *   Multi-Head Attention for semantic weighting
    *   Global Average Pooling
2.  **Metadata Branch**:
    *   Dense layers processing manual features (capitalization ratios, sentiment polarity, subjectivity).

The branches are concatenated and passed through a dropout layer to a final sigmoid output for binary classification.

## Project Structure
The repository is organized according to scientific project standards:
- `data/`: Contains sample CSV datasets (`True (1).csv` and `Fake (1).csv`).
- `notebooks/`: Includes `news.ipynb`, the complete Jupyter Notebook with data preprocessing, model training, and evaluation.
- `results/`: Stores visual outputs:
  *   `confusion_matrix.png`: Model performance breakdown.
  *   `training_graphs.png`: Accuracy and Loss curves over 5 epochs.
- `report.pdf`: The final IEEE-formatted research paper detailing the study.
- `requirements.txt`: Project dependencies.

## Key Results
*   **Accuracy**: ~99.27% on the test set.
*   **Precision/Recall**: consistently above 0.99 for both classes.
*   **Convergence**: The model achieves stable performance within just 3-5 epochs thanks to the attention mechanism.

## Setup & Usage

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/adithyaanandbtech24-sys/MLDS_Report-Code
   cd MLDS_Report-Code
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

### Execution
Run the notebook from the root directory or within the `notebooks/` folder:
```bash
jupyter notebook notebooks/news.ipynb
```

## Authors
Adithya Anand (B.Tech '24)
