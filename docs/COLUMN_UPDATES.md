# Column Updates And Current Feature Mapping

## Dataset

- Source file: `data/raw/kz.csv`
- Dataset source: [Kaggle: eCommerce Purchase History from Electronics Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-purchase-history-from-electronics-store)
- Project focus: eCommerce recommender system using implicit feedback collaborative filtering with a hybrid extension

## Core Source Columns Used

- `event_time`
- `order_id`
- `product_id`
- `category_id`
- `category_code`
- `brand`
- `price`
- `user_id`

## Engineered Columns In The Current Project

The current pipeline keeps the original Kaggle columns and also creates the following engineered fields:

- `category_level_1`
  - top-level product taxonomy parsed from `category_code`
- `category_level_2`
  - second-level taxonomy parsed from `category_code`
- `category_level_3`
  - third-level taxonomy parsed from `category_code` when available
- `event_date`
  - calendar date extracted from `event_time`
- `event_hour`
  - hour extracted from `event_time`
- `event_dayofweek`
  - day of week extracted from `event_time`
- `event_month`
  - month extracted from `event_time`
- `is_weekend`
  - weekend flag derived from `event_dayofweek`
- `quantity`
  - implicit interaction strength created from the number of events per user-product pair
- `revenue`
  - derived as `price * quantity` in the aggregated interaction frame
- `content_text`
  - combined metadata text built from category hierarchy, `category_code`, and `brand`

## Why The Category Levels Matter

The parsed category hierarchy is retained because it is part of the project's feature engineering story and helps document product taxonomy structure clearly.

These fields are useful for:

- documenting engineered metadata features
- supporting EDA and reporting
- making processed data easier to interpret
- supporting the current hybrid recommender extension

In the updated project, `category_level_1`, `category_level_2`, `category_level_3`, `category_code`, and `brand` are combined into product metadata text. That metadata is transformed into a TF-IDF-based similarity matrix and blended with item-based collaborative filtering in the hybrid recommender.

## Current Pipeline Alignment

The project is currently aligned around the following workflow:

1. `01_EDA.ipynb`
   - problem framing
   - missing-value checks
   - outlier discussion
   - exploratory analysis
2. `02_Feature_Engineering.ipynb`
   - category hierarchy parsing
   - time feature creation
   - RFM features
   - utility matrix construction
   - PCA / dimensionality reduction
   - hybrid metadata preparation
3. `03_Modeling.ipynb`
   - user-based collaborative filtering
   - item-based collaborative filtering
   - matrix factorization with TruncatedSVD
   - hybrid recommender using taxonomy and brand similarity
4. `04_Evaluation.ipynb`
   - held-out recommendation evaluation
   - hybrid recommender comparison
   - ethics and fairness discussion
   - limitations and demo scenario

## Files That Reflect The Current Column Mapping

- `src/data_preprocessing.py`
- `src/feature_engineering.py`
- `src/model_training.py`
- `src/evaluation.py`
- `notebooks/01_EDA.ipynb`
- `notebooks/02_Feature_Engineering.ipynb`
- `notebooks/03_Modeling.ipynb`
- `notebooks/04_Evaluation.ipynb`
- `docs/data_dictionary.md`
- `README.md`

## Status

- Current project files are aligned with the Kaggle dataset structure and the current collaborative-plus-hybrid capstone workflow.
