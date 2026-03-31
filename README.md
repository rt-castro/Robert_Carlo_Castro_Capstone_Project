# eCommerce Recommender System Capstone

This repository contains a capstone project for building an eCommerce recommender system from the Kaggle Electronics Store Purchase History dataset. The final workflow follows the capstone guides and is organized as a structured data science project with modular preprocessing, feature engineering, modeling, and evaluation steps.
GitHub repository:
- [Robert_Carlo_Castro_Capstone_Project](https://github.com/rt-castro/Robert_Carlo_Castro_Capstone_Project)


## Problem Statement

The business problem is product discovery. In a large eCommerce catalog, customers only interact with a very small subset of products, which makes it hard to surface relevant items at the right time.

This project frames the task as an implicit-feedback recommendation problem using historical user-product interactions. The goal is to recommend products a customer is likely to engage with and to support better product discovery, engagement, and downstream conversion.

## Task Type

- Machine learning task: recommender system
- Learning setup: implicit feedback collaborative filtering
- Final model family: collaborative filtering with a hybrid extension
- Final shortlisted models:
  - User-based collaborative filtering
  - Item-based collaborative filtering
  - Matrix factorization with TruncatedSVD
  - Hybrid recommender using item-based CF plus metadata similarity

## Success Metrics

- Technical metrics:
  - Precision@K
  - Recall@K
  - NDCG@K
  - Hit Rate@K
  - RMSE
  - MAE
- Business metrics:
  - Better product discovery
  - Higher recommendation relevance
  - Improved engagement with recommended products
  - Better support for repeat visits and conversion opportunities

## Dataset

- Source: [Kaggle Electronics Store Purchase History](https://www.kaggle.com/datasets/mkechinov/ecommerce-purchase-history-from-electronics-store)
- Main file used: `data/raw/kz.csv`
- Data source type: event-level eCommerce behavior data

The dataset includes:
- event timestamps
- product identifiers
- category identifiers and category hierarchy
- product brand
- product price
- user identifier

Detailed field definitions are documented in [data_dictionary.md](docs/data_dictionary.md).

## Repository Structure

```text
Project/
|-- README.md
|-- requirements.txt
|-- notebooks/
|   |-- 01_EDA.ipynb
|   |-- 02_Feature_Engineering.ipynb
|   |-- 03_Modeling.ipynb
|   `-- 04_Evaluation.ipynb
|-- src/
|   |-- data_preprocessing.py
|   |-- feature_engineering.py
|   |-- model_training.py
|   `-- evaluation.py
|-- data/
|   |-- raw/
|   |   `-- kz.csv
|   `-- processed/
|       |-- cleaned_ecommerce_events.csv
|       |-- model_metrics.csv
|       |-- product_catalog.csv
|       |-- user_item_matrix.csv
|       |-- user_product_interactions.csv
|       `-- user_rfm_features.csv
|-- models/
|   |-- best_model.pkl
|   |-- content_similarity_matrix.pkl
|   |-- content_vectorizer.pkl
|   |-- item_similarity_matrix.pkl
|   |-- user_factors.pkl
|   `-- user_similarity_matrix.pkl
|-- docs/
|   |-- COLUMN_UPDATES.md
|   `-- data_dictionary.md
`-- reports/
```

## Workflow

The project is organized into four main notebooks:

1. [01_EDA.ipynb](notebooks/01_EDA.ipynb)
   - problem framing
   - dataset understanding
   - missing-value checks
   - outlier discussion
   - exploratory data analysis
2. [02_Feature_Engineering.ipynb](notebooks/02_Feature_Engineering.ipynb)
   - interaction aggregation
   - category hierarchy parsing
   - time-based feature creation
   - user-level RFM features
   - utility matrix construction
   - feature selection discussion
   - PCA / dimensionality reduction
3. [03_Modeling.ipynb](notebooks/03_Modeling.ipynb)
   - user-based collaborative filtering
   - item-based collaborative filtering
   - matrix factorization with TruncatedSVD
   - hybrid recommender combining item similarity with metadata similarity
4. [04_Evaluation.ipynb](notebooks/04_Evaluation.ipynb)
   - held-out recommendation evaluation
   - model comparison
   - ethics and fairness discussion
   - limitations and demo scenario

## Final Model Selection

Based on the last completed held-out evaluation in Notebook 4:

- Hybrid recommender is the strongest current model on the saved held-out benchmark
- Item-based collaborative filtering is the strongest pure collaborative filtering baseline
- User-based collaborative filtering is a reasonable comparison baseline
- TruncatedSVD underperforms the neighborhood-based models on the current evaluation sample

The current capstone recommendation is to use the hybrid recommender as the final selected model because it achieved the strongest overall ranking performance on the evaluation notebook. Item-based collaborative filtering remains the most practical simple baseline and the easiest model to operationalize first if a staged rollout is preferred.

The hybrid recommender is included as an important project extension because it uses the engineered taxonomy hierarchy (`category_level_1`, `category_level_2`, `category_level_3`) and brand metadata directly in recommendation scoring. This makes the feature-engineering step meaningful to the modeling workflow, especially for explainability, cold-start support, and future hybrid tuning.

## Ethics, Fairness, and Limitations

This project includes an explicit discussion of:
- explainability limits for collaborative filtering
- how the hybrid model makes recommendations more interpretable through category and brand similarity
- catalog concentration and popularity bias
- cold-start limitations for new users and products
- fairness checks across non-sensitive operational groups such as low-activity vs high-activity users

Because the dataset does not include protected attributes, a sensitive-group fairness audit is limited. The project therefore documents this limitation and proposes mitigation strategies that are realistic for the available data.

## Installation

```bash
pip install -r requirements.txt
```

## Reproducibility

Run the pipeline from the project root:

```bash
python src/model_training.py
```

Recommended notebook order:

```text
notebooks/01_EDA.ipynb
notebooks/02_Feature_Engineering.ipynb
notebooks/03_Modeling.ipynb
notebooks/04_Evaluation.ipynb
```

Saved model artifacts are written to [models](models/).

## Submission Materials

Submission support files are stored under [reports](reports/), including:
- technical presentation outline
- business presentation outline

## Author

Carlo

